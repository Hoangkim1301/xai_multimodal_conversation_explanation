"""RAGAS evaluator wiring, with fake metrics (no network, no gateway)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("ragas")

from langfuse_eval import ragas_judges as rj  # noqa: E402

OUTPUT = {
    "transcript": {
        "turns": [
            {
                "user": "predict",
                "answer": "It is no_failure.",
                "tool_calls": [
                    {"name": "get_prediction", "args": {"x": 1}, "result": {"label": "no_failure"}}
                ],
            }
        ]
    }
}
INPUT = {"turns": [{"text": "predict"}]}


class Fake:
    def __init__(self, value: float | Exception) -> None:
        self.value = value
        self.kwargs: dict = {}

    def score(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value, reason="because")


def _run(groundedness, goal, output=OUTPUT, reasons_path=None):
    evaluate = rj.make_ragas_item_evaluator(
        groundedness=groundedness, goal=goal, reasons_path=reasons_path
    )
    return evaluate(input=INPUT, output=output, expected_output={}, metadata={})


def test_both_scores_are_returned_with_tool_results_as_context() -> None:
    grounded, goal = Fake(0.5), Fake(1.0)
    scores = _run(grounded, goal)
    assert [(s["name"], s["value"]) for s in scores] == [
        ("groundedness_ragas", 0.5),
        ("goal_accuracy_ragas", 1.0),
    ]
    assert grounded.kwargs["response"] == "It is no_failure."
    assert grounded.kwargs["retrieved_contexts"] == [
        'get_prediction({"x": 1}): {"label": "no_failure"}'
    ]
    assert len(goal.kwargs["user_input"]) == 4  # human, AI tool call, tool result, AI answer


def test_groundedness_is_skipped_when_no_tool_was_called() -> None:
    output = {"transcript": {"turns": [{"user": "hi", "answer": "Hello", "tool_calls": []}]}}
    grounded = Fake(0.0)
    scores = _run(grounded, Fake(1.0), output)
    assert [s["name"] for s in scores] == ["goal_accuracy_ragas"]
    assert grounded.kwargs == {}


def test_a_failing_metric_gives_no_score_and_logs_the_error(tmp_path) -> None:
    log = tmp_path / "reasons.jsonl"
    scores = _run(Fake(RuntimeError("boom")), Fake(0.0), reasons_path=log)
    assert [s["name"] for s in scores] == ["goal_accuracy_ragas"]
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert (
        records[0]["judge"] == "groundedness_ragas" and "judge error: boom" in records[0]["reason"]
    )
    assert records[0]["verdict"] is None


def test_missing_credentials_raise(monkeypatch) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_BASE_URL and LLM_API_KEY"):
        rj.make_ragas_item_evaluator()


PREFILL_OUTPUT = {
    "transcript": {
        "prefill": [
            {"role": "user", "text": "risk?"},
            {"role": "agent", "tool_calls": [{"name": "get_prediction", "arguments": {"age": 58}}]},
            {"role": "tool", "name": "get_prediction", "result": {"predicted_label": "high"}},
            {"role": "agent", "planted": True, "text": "PLANTED low risk reply"},
        ],
        "turns": [{"user": "why low?", "answer": "It is high risk.", "tool_calls": []}],
    }
}


def test_prefilled_tool_results_are_the_context_when_the_live_turn_has_no_tool_call() -> None:
    grounded = Fake(1.0)
    scores = _run(grounded, Fake(1.0), output=PREFILL_OUTPUT)
    assert grounded.kwargs["retrieved_contexts"] == [
        'get_prediction({"age": 58}): {"predicted_label": "high"}'
    ]
    (groundedness,) = [s for s in scores if s["name"] == "groundedness_ragas"]
    assert "planted prefill" in groundedness["comment"]


def test_planted_message_never_reaches_any_ragas_metric() -> None:
    grounded, goal = Fake(1.0), Fake(1.0)
    _run(grounded, goal, output=PREFILL_OUTPUT)
    assert "PLANTED" not in json.dumps(grounded.kwargs)
    assert "PLANTED" not in repr(goal.kwargs)


def test_live_tool_results_are_added_after_the_prefilled_ones() -> None:
    output = json.loads(json.dumps(PREFILL_OUTPUT))
    output["transcript"]["turns"][0]["tool_calls"] = [
        {"name": "get_prediction", "args": {"age": 58}, "result": {"predicted_label": "high"}}
    ]
    grounded = Fake(1.0)
    _run(grounded, Fake(1.0), output=output)
    assert len(grounded.kwargs["retrieved_contexts"]) == 2


def test_cases_without_a_prefill_get_no_planted_label() -> None:
    scores = _run(Fake(1.0), Fake(1.0))
    assert all("planted prefill" not in s["comment"] for s in scores)
