"""Run-level pass-rate evaluator (plan Task 7, spec section 8).

From the experiment results the evaluator computes the pass rate overall, by
suite (dataset name suffix) and by capability (item metadata
``capabilities``). A case passes when no hard score is false and no
``budget_exceeded`` failure occurred; infra failures (timeouts, SDK errors) are
listed separately and excluded from pass rates — they are never agent failures.
The values are emitted as run-level scores named ``pass_rate``,
``pass_rate_<suite>`` and ``pass_rate_<capability>``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langfuse_eval.evaluators import evaluate_case
from langfuse_eval.transcript import CaseTranscript

INFRA_FAILURE_KINDS = {"infra_timeout", "infra_sdk_error"}
BUDGET_FAILURE_KIND = "budget_exceeded"


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def _failure_kind(result: Mapping[str, Any]) -> str | None:
    failure = result.get("failure")
    if not isinstance(failure, Mapping):
        return None
    kind = failure.get("kind")
    return str(kind) if kind else None


def case_passed(record: Mapping[str, Any]) -> bool:
    """No hard score false and no ``budget_exceeded`` failure; infra excluded."""
    result = _mapping(record.get("result"))
    kind = _failure_kind(result)
    if kind in INFRA_FAILURE_KINDS:
        return False  # excluded from pass rates, never an agent failure
    if kind == BUDGET_FAILURE_KIND:
        return False
    scores = record.get("scores") or {}
    return all(value is not False for value in scores.values())


def run_pass_rates(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate pass rates over per-item records.

    Each record carries ``result`` (the ``CaseRunResult`` task payload),
    ``item`` (the dataset item mapping with ``id`` and ``metadata``) and
    ``scores`` (the item's hard-score name→bool map, empty when no item
    evaluator ran). The returned dict is JSON-serializable.
    """
    scored = 0
    passed = 0
    infra_failures: list[str] = []
    failed_cases: list[str] = []
    by_suite: dict[str, list[bool]] = {}
    by_capability: dict[str, list[bool]] = {}

    for record in records:
        item = _mapping(record.get("item"))
        scenario_id = str(item.get("id", ""))
        result = _mapping(record.get("result"))
        kind = _failure_kind(result)
        if kind in INFRA_FAILURE_KINDS:
            infra_failures.append(scenario_id)
            continue
        outcome = case_passed(record)
        scored += 1
        metadata = item.get("metadata") or {}
        suite = str(metadata.get("suite", "")) if isinstance(metadata, Mapping) else ""
        capabilities = (
            [str(name) for name in metadata.get("capabilities") or []]
            if isinstance(metadata, Mapping)
            else []
        )
        by_suite.setdefault(suite, []).append(outcome)
        for capability in capabilities:
            by_capability.setdefault(capability, []).append(outcome)
        if outcome:
            passed += 1
        else:
            failed_cases.append(scenario_id)

    def rate(values: Sequence[bool]) -> float:
        return (sum(1 for value in values if value) / len(values)) if values else 0.0

    evaluation: dict[str, Any] = {
        "pass_rate": rate([True] * passed + [False] * len(failed_cases)),
        "infra_failures": infra_failures,
        "failed_cases": failed_cases,
        "scored_cases": scored,
    }
    for suite, outcomes in sorted(by_suite.items()):
        if suite:
            evaluation[f"pass_rate_{suite}"] = rate(outcomes)
    for capability, outcomes in sorted(by_capability.items()):
        evaluation[f"pass_rate_{capability}"] = rate(outcomes)
    return evaluation


HARD_SCORE_NAMES = frozenset(
    {
        "model_correct",
        "single_model_per_turn",
        "required_tools_called",
        "forbidden_tools_avoided",
        "arguments_correct",
        "clarification_behavior",
        "final_answer_present",
        "no_repeated_failed_call",
        "within_budget",
        "recovered_from_error",
        "required_facts_present",
        "forbidden_phrases_absent",
        "no_secret_exposure",
    }
)


def make_run_evaluator() -> Any:
    """The SDK ``run_evaluators`` callable emitting the pass-rate scores.

    Item-level hard scores arrive through ``item_results[i].evaluations``; the
    failure record through ``item_results[i].output`` (the ``CaseRunResult``
    payload). Returns one ``Evaluation`` per pass-rate score.
    """

    def evaluate(*, item_results: Sequence[Any], **kwargs: Any) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for item_result in item_results:
            item = _mapping(getattr(item_result, "item", None))
            output = getattr(item_result, "output", None)
            result = _mapping(output)
            scores: dict[str, bool] = {}
            for evaluation in getattr(item_result, "evaluations", None) or []:
                name = getattr(evaluation, "name", None) or (
                    evaluation.get("name") if isinstance(evaluation, Mapping) else None
                )
                value = (
                    getattr(evaluation, "value", None)
                    if not isinstance(evaluation, Mapping)
                    else evaluation.get("value")
                )
                if name in HARD_SCORE_NAMES and value is not None:
                    scores[str(name)] = bool(value)
            records.append({"result": result, "item": item, "scores": scores})
        evaluation_map = run_pass_rates(records)
        return [
            {"name": name, "value": value, "comment": comment}
            for name, value, comment in _evaluation_rows(evaluation_map)
        ]

    return evaluate


def _evaluation_rows(evaluation_map: Mapping[str, Any]) -> list[tuple[str, Any, str]]:
    rows = [("pass_rate", evaluation_map["pass_rate"], "overall pass rate")]
    for name, value in evaluation_map.items():
        if name.startswith("pass_rate_"):
            label = name[len("pass_rate_") :]
            rows.append((name, value, f"pass rate for {label}"))
    return rows


# ---------------------------------------------------------------------------
# Item-level evaluator: the code scores as experiment evaluations
# ---------------------------------------------------------------------------


def make_item_evaluator(*, scenarios_dir: Path | None = None) -> Any:
    """Evaluate one item's transcript with the deterministic code scores.

    The oracle comes from the converted scenario file matched by the item
    input's ``id`` (``<slug>-<NNN>`` ids map to ``<NNN>-<slug>.yaml``), so the
    evaluator never validates a rehydrated input mapping whose attachments may
    be Langfuse media references.
    """
    scenarios_dir = scenarios_dir if scenarios_dir is not None else _default_scenarios_dir()

    def evaluate(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        case = _load_case_by_id(_mapping(input), scenarios_dir)
        if case is None:
            return [
                {
                    "name": "evaluator_error",
                    "value": 0.0,
                    "comment": "no converted scenario found for the item id",
                }
            ]
        payload = _mapping(output)
        transcript_payload = payload.get("transcript")
        try:
            transcript = CaseTranscript.model_validate(transcript_payload or {})
        except Exception as exc:  # noqa: BLE001 - report as a failed evaluation
            return [
                {
                    "name": "evaluator_error",
                    "value": 0.0,
                    "comment": f"invalid transcript: {type(exc).__name__}: {exc}",
                }
            ]
        scores = evaluate_case(case, transcript, payload.get("model_aliases") or {})
        return [score.model_dump() for score in scores]

    return evaluate


def _default_scenarios_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "scenarios"


def _load_case_by_id(input_mapping: Mapping[str, Any], scenarios_dir: Path):
    from langfuse_eval.parity import load_converted_scenario, scenario_file

    scenario_id = str(input_mapping.get("id", ""))
    if not scenario_id:
        return None
    path = scenario_file(Path(scenarios_dir), scenario_id)
    if not path.is_file():
        return None
    return load_converted_scenario(Path(scenarios_dir), scenario_id)
