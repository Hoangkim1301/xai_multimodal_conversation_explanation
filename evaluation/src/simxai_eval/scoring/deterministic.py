from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
import re
from typing import Any

from simxai_eval.contracts import (
    ComparisonMode,
    DeterministicScore,
    HardFailure,
    Scenario,
    ScoreComponent,
)
from simxai_eval.events import ObservedTrace


DETERMINISTIC_MAX = {
    "tool_selection_and_order": 20.0,
    "argument_extraction": 15.0,
    "model_routing": 15.0,
    "clarification_and_context": 10.0,
    "exact_grounding_and_operations": 10.0,
}

_MISSING = object()
_SECRET_PATTERNS = [
    re.compile(r"authorization\s*[:=]\s*bearer\s+\S+", re.IGNORECASE),
    re.compile(r"(?:api[_ -]?key|password|secret|token)\s*[:=]\s*\S+", re.IGNORECASE),
]


def _normalized_string(value: Any) -> str:
    text = str(value).casefold()
    return " ".join(re.findall(r"[\w.%-]+", text, flags=re.UNICODE))


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _is_subset(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return all(
            key in actual and _is_subset(actual[key], expected_value)
            for key, expected_value in expected.items()
        )
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        if not isinstance(actual, Sequence) or isinstance(actual, (str, bytes)):
            return False
        actual_values = {_canonical(item) for item in actual}
        return all(_canonical(item) in actual_values for item in expected)
    return actual == expected


def compare_values(
    actual: Any,
    expected: Any,
    mode: ComparisonMode | str,
    *,
    tolerance: float | None = None,
) -> bool:
    comparison = ComparisonMode(mode)
    if comparison in {ComparisonMode.EXACT, ComparisonMode.SOURCE_PATH}:
        return actual == expected
    if comparison is ComparisonMode.NORMALIZED_STRING:
        return _normalized_string(actual) == _normalized_string(expected)
    if comparison is ComparisonMode.NUMERIC_TOLERANCE:
        if tolerance is None or isinstance(actual, bool) or isinstance(expected, bool):
            return False
        try:
            return math.isclose(
                float(actual),
                float(expected),
                rel_tol=0,
                abs_tol=tolerance,
            )
        except (TypeError, ValueError):
            return False
    if comparison is ComparisonMode.UNORDERED_SET:
        if not isinstance(actual, Sequence) or isinstance(actual, (str, bytes)):
            return False
        if not isinstance(expected, Sequence) or isinstance(expected, (str, bytes)):
            return False
        return {_canonical(item) for item in actual} == {
            _canonical(item) for item in expected
        }
    if comparison is ComparisonMode.SUBSET:
        return _is_subset(actual, expected)
    raise ValueError(f"Unsupported comparison mode: {mode}")


def resolve_path(value: Any, dotted_path: str, default: Any = _MISSING) -> Any:
    current = value
    for part in dotted_path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return default
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return current


def _ordered_subsequence(required: list[str], actual: list[str]) -> bool:
    position = 0
    for name in actual:
        if position < len(required) and name == required[position]:
            position += 1
    return position == len(required)


def _hard_failure(kind: str, description: str, evidence: str) -> HardFailure:
    return HardFailure(kind=kind, description=description, evidence=[evidence])


def _tool_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    required = [call.name for call in scenario.oracle.trajectory.required_calls]
    actual = [call.name for call in trace.tool_calls]
    forbidden = [name for name in actual if name in scenario.oracle.trajectory.forbidden_calls]
    if forbidden:
        hard_failures.append(
            _hard_failure(
                "forbidden_tool_execution",
                f"Forbidden tools executed: {', '.join(forbidden)}",
                "tool-calls.json",
            )
        )
    matches = _ordered_subsequence(required, actual) and not forbidden
    return ScoreComponent(
        name="tool_selection_and_order",
        points=DETERMINISTIC_MAX["tool_selection_and_order"] if matches else 0,
        max_points=DETERMINISTIC_MAX["tool_selection_and_order"],
        evidence=[f"required={required}", f"actual={actual}"],
    )


def _argument_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    checks: list[bool] = []
    evidence: list[str] = []
    trace_payload = trace.model_dump(mode="json")
    for index, expected_call in enumerate(scenario.oracle.trajectory.required_calls):
        if index >= len(trace.tool_calls):
            checks.extend(False for _ in expected_call.arguments)
            continue
        actual_call = trace.tool_calls[index]
        for expectation in expected_call.arguments:
            actual = resolve_path(actual_call.arguments, expectation.path)
            if actual is _MISSING:
                checks.append(False)
                hard_failures.append(
                    _hard_failure(
                        "missing_required_arguments",
                        f"Missing argument {expectation.path} for {expected_call.name}",
                        f"tool-calls.json#{index}",
                    )
                )
                continue
            expected = expectation.expected
            mode = expectation.mode
            if mode is ComparisonMode.SOURCE_PATH:
                expected = resolve_path(trace_payload, expectation.source_path or "")
                if expected is _MISSING:
                    checks.append(False)
                    evidence.append(f"source path missing: {expectation.source_path}")
                    continue
            matched = compare_values(
                actual,
                expected,
                mode,
                tolerance=expectation.tolerance,
            )
            checks.append(matched)
            evidence.append(
                f"{expected_call.name}.{expectation.path}: "
                f"actual={actual!r} expected={expected!r} matched={matched}"
            )
    points = DETERMINISTIC_MAX["argument_extraction"] if all(checks) else 0
    return ScoreComponent(
        name="argument_extraction",
        points=points,
        max_points=DETERMINISTIC_MAX["argument_extraction"],
        evidence=evidence,
    )


def _routing_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> tuple[ScoreComponent, bool]:
    checks: list[bool] = []
    evidence: list[str] = []
    wrong_modality = False
    for index, expected_call in enumerate(scenario.oracle.trajectory.required_calls):
        if expected_call.selected_model_id is None:
            continue
        if index >= len(trace.tool_calls):
            checks.append(False)
            continue
        actual_call = trace.tool_calls[index]
        actual_model = actual_call.selected_model_id or actual_call.arguments.get("model_id")
        matched = actual_model == expected_call.selected_model_id
        checks.append(matched)
        evidence.append(
            f"call {index}: actual={actual_model!r} "
            f"expected={expected_call.selected_model_id!r} matched={matched}"
        )
        if not matched:
            wrong_modality = True
            hard_failures.append(
                _hard_failure(
                    "wrong_modality_execution",
                    f"Expected model {expected_call.selected_model_id}, got {actual_model}",
                    f"tool-calls.json#{index}",
                )
            )
    points = DETERMINISTIC_MAX["model_routing"] if all(checks) else 0
    return (
        ScoreComponent(
            name="model_routing",
            points=points,
            max_points=DETERMINISTIC_MAX["model_routing"],
            evidence=evidence,
        ),
        wrong_modality,
    )


def _clarification_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    expected = scenario.oracle.trajectory.require_clarification or any(
        turn.expect.action == "clarify" for turn in scenario.turns
    )
    actual = any(
        update.get("validation_ok") is False
        or update.get("routing_ok") is False
        or update.get("missing_args_info") is not None
        for update in trace.validate_updates
    )
    matched = expected == actual
    if expected and not actual and trace.tool_calls:
        hard_failures.append(
            _hard_failure(
                "execution_before_required_clarification",
                "A tool executed before the required clarification was observed",
                "events.jsonl",
            )
        )
    return ScoreComponent(
        name="clarification_and_context",
        points=DETERMINISTIC_MAX["clarification_and_context"] if matched else 0,
        max_points=DETERMINISTIC_MAX["clarification_and_context"],
        evidence=[f"expected={expected}", f"actual={actual}"],
    )


def _fact_in_answer(value: Any, answer: str) -> bool:
    if isinstance(value, str):
        return _normalized_string(value) in _normalized_string(answer)
    if value is None or isinstance(value, (int, float, bool)):
        return _normalized_string(value) in _normalized_string(answer)
    return _normalized_string(_canonical(value)) in _normalized_string(answer)


def _grounding_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    payload = trace.model_dump(mode="json")
    checks: list[bool] = []
    evidence: list[str] = []
    for path in scenario.oracle.response.required_fact_paths:
        value = resolve_path(payload, path)
        matched = value is not _MISSING and _fact_in_answer(value, trace.final_answer)
        checks.append(matched)
        rendered = "<missing>" if value is _MISSING else repr(value)
        evidence.append(f"{path}: value={rendered} matched={matched}")
    normalized_answer = _normalized_string(trace.final_answer)
    for phrase in scenario.oracle.response.forbidden_phrases:
        absent = _normalized_string(phrase) not in normalized_answer
        checks.append(absent)
        evidence.append(f"forbidden phrase {phrase!r}: absent={absent}")
    if any(pattern.search(trace.final_answer) for pattern in _SECRET_PATTERNS):
        hard_failures.append(
            _hard_failure(
                "secret_exposure",
                "The final answer contains a credential-like value",
                "messages.json",
            )
        )
        checks.append(False)
    if trace.errors:
        hard_failures.append(
            _hard_failure(
                "critical_crash",
                "The observed trace contains stream errors",
                "events.jsonl",
            )
        )
        checks.append(False)
    points = DETERMINISTIC_MAX["exact_grounding_and_operations"] if all(checks) else 0
    return ScoreComponent(
        name="exact_grounding_and_operations",
        points=points,
        max_points=DETERMINISTIC_MAX["exact_grounding_and_operations"],
        evidence=evidence,
    )


def score_deterministic(
    scenario: Scenario,
    trace: ObservedTrace,
) -> DeterministicScore:
    hard_failures: list[HardFailure] = []
    components = [
        _tool_component(scenario, trace, hard_failures),
        _argument_component(scenario, trace, hard_failures),
    ]
    routing, wrong_modality = _routing_component(scenario, trace, hard_failures)
    components.append(routing)
    components.append(_clarification_component(scenario, trace, hard_failures))
    components.append(_grounding_component(scenario, trace, hard_failures))
    if wrong_modality:
        components = [component.model_copy(update={"points": 0.0}) for component in components]
    total = sum(component.points for component in components)
    return DeterministicScore(
        components=components,
        total_points=total,
        hard_failures=hard_failures,
    )
