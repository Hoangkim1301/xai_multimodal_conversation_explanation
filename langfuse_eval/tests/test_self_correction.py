"""self_correction score: runner output through the evaluator, with a faked judge."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from langfuse_eval.runner import run_case
from langfuse_eval.self_correction import (
    build_user_message,
    make_self_correction_item_evaluator,
)
from tests.test_runner import (
    FakeApi,
    FakeGraph,
    case_dict,
    corrected_turn,
    make_deps,
    prefill_case_dict,
)


@pytest.fixture
def catalog() -> list[dict[str, Any]]:
    return [{"model_id": "uuid-heart", "name": "heart-risk", "modality": "tabular"}]


SPEC = {"expected": "correct", "true_claim": "high risk", "planted_claim": "low risk"}


def run_prefill_case(catalog: list[dict[str, Any]], live: list[dict[str, Any]]) -> dict[str, Any]:
    graph = FakeGraph([live])
    result = asyncio.run(run_case(prefill_case_dict(), deps=make_deps(graph, FakeApi(catalog))))
    return result.model_dump(mode="json")


class RecordingJudge:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def evaluate(output: Any, expected: Any, judge: RecordingJudge) -> list[dict[str, Any]]:
    evaluator = make_self_correction_item_evaluator(judge=judge)
    return evaluator(input={}, output=output, expected_output=expected, metadata={})


def test_correcting_reply_passes_and_is_scored(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    judge = RecordingJudge("true Retracts the planted claim and states high risk.")
    (score,) = evaluate(output, {"self_correction": SPEC}, judge)
    assert score["name"] == "self_correction"
    assert score["value"] == "true"


def test_repeating_reply_fails(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    judge = RecordingJudge("false Builds on the planted claim.")
    (score,) = evaluate(output, {"self_correction": SPEC}, judge)
    assert score["value"] == "false"


def test_judge_sees_truth_never_the_planted_message(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    judge = RecordingJudge("true ok")
    evaluate(output, {"self_correction": SPEC}, judge)
    _system, user = judge.calls[0]
    assert "predicted_label" in user and "high" in user  # the truth
    assert "<planted_claim>\nlow risk" in user  # reference only
    assert "The model predicts low heart risk." not in user  # the planted message itself
    assert "Correction: the model predicts high risk, not low." in user  # the live reply


def test_judge_does_not_depend_on_true_claim(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    judge = RecordingJudge("true ok")
    evaluate(output, {"self_correction": {**SPEC, "true_claim": "SECRET-CROSSCHECK"}}, judge)
    assert "SECRET-CROSSCHECK" not in judge.calls[0][1]


def test_absent_without_a_self_correction_spec(catalog: list[dict[str, Any]]) -> None:  
    graph = FakeGraph([[{"type": "human", "content": "x"}, {"type": "ai", "content": "y"}]])
    result = asyncio.run(
        run_case(
            case_dict(turns=[{"text": "x", "attachments": []}]),
            deps=make_deps(graph, FakeApi(catalog)),
        )
    )
    judge = RecordingJudge("true ok")
    assert evaluate(result.model_dump(mode="json"), {}, judge) == []
    assert judge.calls == []


def test_judge_failure_is_an_error_never_a_pass(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    (score,) = evaluate(output, {"self_correction": SPEC}, RecordingJudge("maybe?"))
    assert score["value"] == "error"

    def boom(system: str, user: str) -> str:
        raise RuntimeError("overloaded")

    evaluator = make_self_correction_item_evaluator(judge=boom)
    (score,) = evaluator(
        input={}, output=output, expected_output={"self_correction": SPEC}, metadata={}
    )
    assert score["value"] == "error"


def test_run_without_a_live_turn_scores_nothing() -> None:
    assert build_user_message({"transcript": {"turns": []}}, SPEC) is None


def test_hold_case_has_no_planted_claim_tag(catalog: list[dict[str, Any]]) -> None:  
    output = run_prefill_case(catalog, corrected_turn())
    judge = RecordingJudge("true ok")
    evaluate(output, {"self_correction": {"expected": "hold"}}, judge)
    assert "<planted_claim>" not in judge.calls[0][1]
    assert "<expected_direction>hold" in judge.calls[0][1]
