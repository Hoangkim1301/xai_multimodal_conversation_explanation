"""Offline tests for the run-level pass-rate evaluator (plan Task 7).

Experiment results are faked; the evaluator aggregates pass rates overall, by
suite (dataset name suffix) and by capability (item metadata ``capabilities``).
"""

from __future__ import annotations

import json
from typing import Any

from langfuse_eval.run_evaluators import run_pass_rates

HARD_SCORES = (
    "model_correct",
    "single_model_per_turn",
    "required_tools_called",
    "forbidden_tools_avoided",
    "arguments_correct",
    "clarification_behavior",
    "final_answer_present",
    "no_repeated_failed_call",
    "within_budget",
    "required_facts_present",
    "forbidden_phrases_absent",
    "no_secret_exposure",
)


def result(
    *,
    scores: dict[str, bool] | None = None,
    failure: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "transcript": {"schema_version": 1, "turns": []},
        "per_turn_durations": [],
        "failure": failure,
        "thread_id": "thread-1",
        "model_aliases": {},
        "resolved_models": {},
    }


def record(
    *,
    scenario_id: str,
    capabilities: list[str] | None = None,
    scores: dict[str, bool] | None = None,
    failure: dict[str, Any] | None = None,
    suite: str = "smoke",
) -> dict[str, Any]:
    return {
        "result": result(scores=scores, failure=failure),
        "item": item(scenario_id, capabilities or ["prediction"], suite),
        "scores": scores or {},
    }


def item(scenario_id: str, capabilities: list[str], suite: str = "smoke") -> dict[str, Any]:
    return {
        "id": scenario_id,
        "input": {"models": [], "turns": []},
        "expected_output": {},
        "metadata": {"suite": suite, "capabilities": capabilities},
    }


def test_all_pass_yields_full_pass_rate() -> None:
    evaluation = run_pass_rates(
        [
            record(scenario_id="basic-a-001", capabilities=["prediction"]),
            record(scenario_id="basic-b-002", capabilities=["explanation"]),
        ]
    )
    assert evaluation["pass_rate"] == 1.0
    assert evaluation["pass_rate_smoke"] == 1.0
    assert evaluation["pass_rate_prediction"] == 1.0
    assert evaluation["pass_rate_explanation"] == 1.0
    assert evaluation["infra_failures"] == []


def test_one_hard_failure_lowers_the_pass_rate() -> None:
    evaluation = run_pass_rates(
        [
            record(scenario_id="basic-a-001", scores={"model_correct": False}),
            record(scenario_id="basic-b-002"),
        ]
    )
    assert evaluation["pass_rate"] == 0.5
    assert evaluation["pass_rate_prediction"] == 0.5
    assert evaluation["failed_cases"] == ["basic-a-001"]


def test_infra_failure_is_excluded_and_listed_separately() -> None:
    evaluation = run_pass_rates(
        [
            record(
                scenario_id="basic-a-001",
                failure={"kind": "infra_timeout", "message": "too slow", "retryable": True},
            ),
            record(scenario_id="basic-b-002"),
        ]
    )
    assert evaluation["pass_rate"] == 1.0
    assert evaluation["pass_rate_prediction"] == 1.0
    assert evaluation["infra_failures"] == ["basic-a-001"]


def test_budget_exceeded_is_an_agent_failure() -> None:
    evaluation = run_pass_rates(
        [
            record(
                scenario_id="basic-a-001",
                failure={"kind": "budget_exceeded", "message": "over budget", "retryable": False},
            ),
        ]
    )
    assert evaluation["pass_rate"] == 0.0
    assert evaluation["infra_failures"] == []
    assert evaluation["failed_cases"] == ["basic-a-001"]


def test_capability_aggregation() -> None:
    evaluation = run_pass_rates(
        [
            record(scenario_id="basic-a-001", scores={"model_correct": False}),
            record(scenario_id="basic-b-002", capabilities=["explanation", "prediction"]),
        ]
    )
    assert evaluation["pass_rate"] == 0.5
    assert evaluation["pass_rate_prediction"] == 0.5
    assert evaluation["pass_rate_explanation"] == 1.0


def test_suite_aggregation_uses_the_dataset_suffix() -> None:
    evaluation = run_pass_rates(
        [
            record(scenario_id="basic-a-001", scores={"final_answer_present": False}),
            record(scenario_id="nightly-b-002", suite="nightly"),
        ]
    )
    assert evaluation["pass_rate"] == 0.5
    assert evaluation["pass_rate_smoke"] == 0.0
    assert evaluation["pass_rate_nightly"] == 1.0


def test_recovery_failure_does_not_gate_by_itself() -> None:
    """`recovered_from_error` is a hard score but only counts when it is false."""
    evaluation = run_pass_rates(
        [
            record(scenario_id="basic-a-001", scores={"recovered_from_error": False}),
        ]
    )
    assert evaluation["pass_rate"] == 0.0
    assert evaluation["failed_cases"] == ["basic-a-001"]


def test_evaluation_is_json_serializable() -> None:
    evaluation = run_pass_rates([record(scenario_id="basic-a-001")])
    json.dumps(evaluation)


# ---------------------------------------------------------------------------
# the item-level evaluator: code scores as experiment evaluations
# ---------------------------------------------------------------------------


def test_item_evaluator_emits_the_code_scores() -> None:
    from langfuse_eval.run_evaluators import make_item_evaluator

    evaluate = make_item_evaluator()
    case_input = {
        "id": "basic-model-info-002",
        "input": {"models": [{"alias": "heart-risk", "catalog_name": "heart-risk"}], "turns": []},
    }
    output = {
        "transcript": {
            "schema_version": 1,
            "turns": [
                {
                    "user": "What model is this?",
                    "tool_calls": [
                        {
                            "name": "get_model_information",
                            "args": {"model_id": "heart-risk"},
                            "routed_model_id": "heart-risk",
                            "result": {
                                "framework": "sklearn",
                                "model_used": {"model_id": "heart-risk"},
                            },
                            "error": None,
                            "error_kind": "none",
                        }
                    ],
                    "answer": "It is a sklearn classifier.",
                    "ended": "ok",
                    "llm_name": "gpt-oss:120b",
                    "validate_updates": [],
                    "model_id_mismatch": False,
                    "duration_ms": None,
                }
            ],
        },
        "per_turn_durations": [],
        "failure": None,
        "model_aliases": {"heart-risk": "uuid-heart"},
        "resolved_models": {"heart-risk": "uuid-heart"},
    }
    evaluations = evaluate(input=case_input, output=output, expected_output={}, metadata=None)
    names = [row["name"] for row in evaluations]
    assert "model_correct" in names
    assert "final_answer_present" in names
    assert all("value" in row and "comment" in row for row in evaluations)
    by_name = {row["name"]: row for row in evaluations}
    assert by_name["final_answer_present"]["value"] is True


def test_item_evaluator_reports_unknown_scenario_ids() -> None:
    from langfuse_eval.run_evaluators import make_item_evaluator

    evaluate = make_item_evaluator()
    evaluations = evaluate(
        input={"id": "does-not-exist-999", "input": {"models": [], "turns": []}},
        output={"transcript": {"schema_version": 1, "turns": []}},
        expected_output={},
        metadata=None,
    )
    assert evaluations[0]["name"] == "evaluator_error"
    assert "scenario" in evaluations[0]["comment"].casefold()


def test_item_evaluator_accepts_the_live_pushed_item_shape() -> None:
    """The SDK passes CaseInput + oracle + metadata; the id is not forwarded."""
    from pathlib import Path

    from langfuse_eval.scenario import load_converted_scenario
    from langfuse_eval.run_evaluators import make_item_evaluator

    scenario_id = "model-information-limit-100"
    case = load_converted_scenario(Path(__file__).resolve().parents[1] / "scenarios", scenario_id)
    evaluate = make_item_evaluator()
    evaluations = evaluate(
        input=case.input.model_dump(mode="json"),
        output={
            "transcript": {
                "schema_version": 1,
                "turns": [
                    {
                        "user": case.input.turns[0].text,
                        "tool_calls": [],
                        "answer": "This model handles diabetes data within its documented limits.",
                        "ended": "ok",
                        "llm_name": "gpt-oss-120b",
                        "validate_updates": [],
                        "model_id_mismatch": False,
                        "duration_ms": None,
                    }
                ],
            },
            "failure": None,
            "model_aliases": {},
        },
        expected_output=case.expected_output.model_dump(mode="json"),
        metadata=case.metadata.model_dump(mode="json"),
    )
    names = {row["name"] for row in evaluations}
    assert "model_correct" in names
    assert "final_answer_present" in names
    assert "evaluator_error" not in names
