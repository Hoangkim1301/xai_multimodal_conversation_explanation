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
from simxai_eval.events import ObservedToolCall, ObservedTrace, ObservedTurn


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


def _turns_for_trace(trace: ObservedTrace) -> list[ObservedTurn]:
    if trace.turns:
        return trace.turns
    return [
        ObservedTurn(
            tool_calls=trace.tool_calls,
            tool_results=trace.tool_results,
            validate_updates=trace.validate_updates,
            custom_steps=trace.custom_steps,
            final_answer=trace.final_answer,
            errors=trace.errors,
        )
    ]


def _actual_call_entries(trace: ObservedTrace) -> list[tuple[int, ObservedToolCall]]:
    return [
        (turn_index, call)
        for turn_index, turn in enumerate(_turns_for_trace(trace))
        for call in turn.tool_calls
    ]


def _match_required_call_indices(
    scenario: Scenario,
    trace: ObservedTrace,
) -> list[int] | None:
    actual_entries = _actual_call_entries(trace)
    matches: list[int] = []
    position = 0
    for expected_call in scenario.oracle.trajectory.required_calls:
        match_index: int | None = None
        for index in range(position, len(actual_entries)):
            turn_index, actual_call = actual_entries[index]
            if actual_call.name != expected_call.name:
                continue
            if expected_call.turn_index is not None and turn_index != expected_call.turn_index:
                continue
            match_index = index
            break
        if match_index is None:
            return None
        matches.append(match_index)
        position = match_index + 1
    return matches


def _aligned_call_indices(
    scenario: Scenario,
    trace: ObservedTrace,
) -> list[int]:
    matches = _match_required_call_indices(scenario, trace)
    if matches is not None:
        return matches
    # Preserve independent argument/routing evidence when the tool name is
    # wrong; tool selection remains the component that records that failure.
    return list(range(min(len(scenario.oracle.trajectory.required_calls), len(_actual_call_entries(trace)))))


def _hard_failure(kind: str, description: str, evidence: str) -> HardFailure:
    return HardFailure(kind=kind, description=description, evidence=[evidence])


def _tool_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    required = [call.name for call in scenario.oracle.trajectory.required_calls]
    actual_entries = _actual_call_entries(trace)
    actual = [call.name for _, call in actual_entries]
    forbidden = [name for name in actual if name in scenario.oracle.trajectory.forbidden_calls]
    if forbidden:
        hard_failures.append(
            _hard_failure(
                "forbidden_tool_execution",
                f"Forbidden tools executed: {', '.join(forbidden)}",
                "trace.jsonl",
            )
        )
    matches = _match_required_call_indices(scenario, trace) is not None and not forbidden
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
    actual_entries = _actual_call_entries(trace)
    matches = _aligned_call_indices(scenario, trace)
    for expected_index, expected_call in enumerate(scenario.oracle.trajectory.required_calls):
        if expected_index >= len(matches):
            checks.append(False)
            checks.extend(False for _ in expected_call.arguments)
            continue
        actual_index = matches[expected_index]
        actual_turn, actual_call = actual_entries[actual_index]
        for expectation in expected_call.arguments:
            actual = resolve_path(actual_call.arguments, expectation.path)
            if actual is _MISSING:
                checks.append(False)
                hard_failures.append(
                    _hard_failure(
                        "missing_required_arguments",
                        f"Missing argument {expectation.path} for {expected_call.name}",
                        f"trace.jsonl#{actual_index}",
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
                f"actual={actual!r} expected={expected!r} turn={actual_turn} matched={matched}"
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
    actual_entries = _actual_call_entries(trace)
    matches = _aligned_call_indices(scenario, trace)
    for expected_index, expected_call in enumerate(scenario.oracle.trajectory.required_calls):
        if expected_call.selected_model_id is None:
            continue
        if expected_index >= len(matches):
            checks.append(False)
            continue
        actual_index = matches[expected_index]
        actual_turn, actual_call = actual_entries[actual_index]
        actual_model = actual_call.selected_model_id or actual_call.arguments.get("model_id")
        matched = actual_model == expected_call.selected_model_id
        checks.append(matched)
        evidence.append(
            f"call {actual_index} (turn {actual_turn}): actual={actual_model!r} "
            f"expected={expected_call.selected_model_id!r} matched={matched}"
        )
        if not matched:
            wrong_modality = True
            hard_failures.append(
                _hard_failure(
                    "wrong_modality_execution",
                    f"Expected model {expected_call.selected_model_id}, got {actual_model}",
                    f"trace.jsonl#{actual_index}",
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
    turns = _turns_for_trace(trace)
    clarification_turns = [
        index for index, turn in enumerate(scenario.turns) if turn.expect.action == "clarify"
    ]
    validation_clarification = any(
        update.get("validation_ok") is False
        or update.get("routing_ok") is False
        or update.get("missing_args_info") is not None
        for update in trace.validate_updates
    )
    if clarification_turns:
        actual = all(
            turn_index < len(turns)
            and not turns[turn_index].tool_calls
            and bool(turns[turn_index].final_answer.strip())
            for turn_index in clarification_turns
        )
    else:
        actual = validation_clarification
    matched = expected == actual
    if scenario.oracle.trajectory.forbid_tools_before_clarification:
        premature_calls = [
            (turn_index, call.name)
            for turn_index in clarification_turns or [0]
            if turn_index < len(turns)
            for call in turns[turn_index].tool_calls
        ]
    else:
        premature_calls = []
    if expected and not actual and premature_calls:
        hard_failures.append(
            _hard_failure(
                "execution_before_required_clarification",
                "A tool executed before the required clarification was observed",
                f"trace.jsonl turns={premature_calls}",
            )
        )
    return ScoreComponent(
        name="clarification_and_context",
        points=DETERMINISTIC_MAX["clarification_and_context"] if matched else 0,
        max_points=DETERMINISTIC_MAX["clarification_and_context"],
        evidence=[
            f"expected={expected}",
            f"actual={actual}",
            f"clarification_turns={clarification_turns}",
        ],
    )


_INCIDENTAL_GROUNDING_KEYS = {
    "base64",
    "bytes",
    "content_type",
    "figure",
    "heatmap",
    "image",
    "image_data",
    "image_bytes",
    "instance_id",
    "model_id",
    "model_input_size",
    "original_size",
    "overlay",
    "padding",
    "preprocessing_applied",
    "raw",
    "resized_content_size",
    "tool_call_id",
}


def _is_incidental_grounding_key(key: Any) -> bool:
    normalized = str(key).casefold()
    return (
        normalized in _INCIDENTAL_GROUNDING_KEYS
        or normalized.endswith("_b64")
        or normalized.endswith("_base64")
    )


def _fact_in_answer(value: Any, answer: str) -> bool:
    if isinstance(value, str):
        return _normalized_string(value) in _normalized_string(answer)
    if isinstance(value, Mapping):
        return any(
            _fact_in_answer(item, answer)
            for key, item in value.items()
            if not _is_incidental_grounding_key(key)
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_fact_in_answer(item, answer) for item in value)
    if value is None or isinstance(value, (int, float, bool)):
        return _normalized_string(value) in _normalized_string(answer)
    return _normalized_string(_canonical(value)) in _normalized_string(answer)


def _grounding_component(
    scenario: Scenario,
    trace: ObservedTrace,
    hard_failures: list[HardFailure],
) -> ScoreComponent:
    payload = trace.model_dump(mode="json")
    turns = _turns_for_trace(trace)
    checks: list[bool] = []
    evidence: list[str] = []
    for path in scenario.oracle.response.required_fact_paths:
        value = resolve_path(payload, path)
        matched = value is not _MISSING and _fact_in_answer(value, trace.final_answer)
        checks.append(matched)
        rendered = "<missing>" if value is _MISSING else repr(value)
        evidence.append(f"{path}: value={rendered} matched={matched}")
    for expectation in scenario.oracle.response.turn_expectations:
        if expectation.turn_index >= len(turns):
            for path in expectation.required_fact_paths:
                checks.append(False)
                evidence.append(
                    f"turn {expectation.turn_index} {path}: missing turn matched=False"
                )
            continue
        turn = turns[expectation.turn_index]
        answer = turn.final_answer
        source_payload: Any = turn.model_dump(mode="json")
        if expectation.source_tool is not None:
            matching_results = [
                result for result in turn.tool_results if result.name == expectation.source_tool
            ]
            source_payload = (
                {"payload": matching_results[-1].payload}
                if matching_results
                else _MISSING
            )
        for path in expectation.required_fact_paths:
            value = (
                _MISSING
                if source_payload is _MISSING
                else resolve_path(source_payload, path)
            )
            matched = value is not _MISSING and _fact_in_answer(value, answer)
            checks.append(matched)
            rendered = "<missing>" if value is _MISSING else repr(value)
            evidence.append(
                f"turn {expectation.turn_index} {expectation.source_tool or 'trace'}.{path}: "
                f"value={rendered} matched={matched}"
            )
        normalized_turn_answer = _normalized_string(answer)
        for phrase in expectation.forbidden_phrases:
            absent = _normalized_string(phrase) not in normalized_turn_answer
            checks.append(absent)
            evidence.append(
                f"turn {expectation.turn_index} forbidden phrase {phrase!r}: absent={absent}"
            )
    normalized_answer = _normalized_string(trace.final_answer)
    for phrase in scenario.oracle.response.forbidden_phrases:
        absent = _normalized_string(phrase) not in normalized_answer
        checks.append(absent)
        evidence.append(f"forbidden phrase {phrase!r}: absent={absent}")
    all_answers = [turn.final_answer for turn in turns] or [trace.final_answer]
    if any(
        pattern.search(answer)
        for pattern in _SECRET_PATTERNS
        for answer in all_answers
    ):
        hard_failures.append(
            _hard_failure(
                "secret_exposure",
                "An assistant answer contains a credential-like value",
                "trace.jsonl",
            )
        )
        checks.append(False)
    if trace.errors:
        hard_failures.append(
            _hard_failure(
                "critical_crash",
                "The observed trace contains stream errors",
                "trace.jsonl",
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
