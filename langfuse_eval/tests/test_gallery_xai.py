"""Per-turn gallery groundedness judge on XAI scenarios (no network: the judge is a fake)."""

from __future__ import annotations

from typing import Any

from langfuse_eval.gallery_xai import (
    aggregate,
    groundedness_context,
    make_xai_gallery_evaluator,
    turn_actions,
)


class FakeJudge:
    """Replies with one groundedness label and records every prompt."""

    def __init__(self, groundedness="Grounded"):
        self.groundedness = groundedness
        self.prompts: list[str] = []

    def __call__(self, system: str, prompt: str, **_: Any) -> str:
        assert "Not grounded" in prompt.rsplit("\n\n", 1)[-1], "only groundedness is judged"
        self.prompts.append(prompt)
        return f"{self.groundedness}. fine."


def _evaluator(judge: FakeJudge, **kwargs: Any):
    return make_xai_gallery_evaluator(
        model="m", base_url="http://x", api_key="k", judge=judge, **kwargs
    )


def _turn(answer: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"answer": answer, "tool_calls": calls or []}


def _call(name: str, result: Any) -> dict[str, Any]:
    return {"name": name, "args": {}, "result": result}


def _expected(*actions: str) -> dict[str, Any]:
    return {
        "response": {
            "turn_expectations": [
                {"turn_index": i, "action": action} for i, action in enumerate(actions)
            ]
        }
    }


def _scores(evaluations: list[Any]) -> dict[str, float]:
    return {e.name: e.value for e in evaluations}


def test_single_turn_scores_groundedness_only_and_no_per_turn_copies():
    judge = FakeJudge()
    result = _evaluator(judge)(
        input={"turns": [{"text": "accuracy?"}]},
        output={
            "transcript": {"turns": [_turn("0.99", [_call("get_model_performance", {"a": 1})])]}
        },
        expected_output=_expected("tool_call"),
    )
    assert _scores(result) == {"groundedness_langfuse": 1.0}


def test_multi_turn_groundedness_is_the_mean_with_per_turn_scores():
    output = {"transcript": {"turns": [_turn("a", [_call("t", 1)]), _turn("b", [_call("t", 2)])]}}
    judge = FakeJudge(groundedness="Somewhat grounded")
    result = _evaluator(judge)(
        input={"turns": [{"text": "q"}] * 2},
        output=output,
        expected_output=_expected("tool_call", "tool_call"),
    )
    assert _scores(result) == {
        "groundedness_langfuse": 0.5,
        "groundedness_langfuse_turn_0": 0.5,
        "groundedness_langfuse_turn_1": 0.5,
    }


def test_clarify_turn_is_not_judged():
    judge = FakeJudge()
    result = _evaluator(judge)(
        input={"turns": [{"text": "which one?"}]},
        output={"transcript": {"turns": [_turn("Which record do you mean?")]}},
        expected_output=_expected("clarify"),
    )
    assert result == []
    assert judge.prompts == []


def test_answer_turn_uses_prefill_history_tool_descriptions_and_catalog():
    judge = FakeJudge()
    prefill = [
        {
            "role": "agent",
            "tool_calls": [{"name": "get_model_performance", "arguments": {"metric": "accuracy"}}],
        },
        {"role": "tool", "name": "get_model_performance", "result": {"accuracy": 0.9964}},
    ]
    result = _evaluator(
        judge,
        tool_descriptions={"get_model_performance": "Return model metrics."},
        model_catalog='{"model_id": "penguins"}',
    )(
        input={"turns": [{"text": "what did you say the accuracy was?"}], "prefill": prefill},
        output={"transcript": {"turns": [_turn("It was 0.9964.")]}},
        expected_output=_expected("answer"),
    )
    assert _scores(result)["groundedness_langfuse"] == 1.0
    prompt = judge.prompts[0]
    assert "0.9964" in prompt
    assert "Return model metrics." in prompt
    assert "penguins" in prompt


def test_groundedness_skipped_when_there_is_no_evidence_at_all():
    judge = FakeJudge()
    result = _evaluator(judge, model_catalog="registry")(
        input={"turns": [{"text": "hi, what can you do?"}]},
        output={"transcript": {"turns": [_turn("I explain classifiers.")]}},
        expected_output=_expected("answer"),
    )
    assert "groundedness_langfuse" not in _scores(result)


def test_tool_call_turn_context_has_this_turn_then_history_only():
    turns = [_turn("a", [_call("first", {"v": 1})]), _turn("b", [_call("second", {"v": 2})])]
    context = groundedness_context({"turns": [{}, {}]}, turns, 1, tool_descriptions="DESC")
    assert context.index("second") < context.index("first")
    assert "DESC" not in context  # this turn called a tool


def test_unlabelled_reply_gives_no_score():
    judge = FakeJudge(groundedness="Maybe")
    result = _evaluator(judge)(
        input={"turns": [{"text": "q"}]},
        output={"transcript": {"turns": [_turn("a", [_call("t", 1)])]}},
        expected_output=_expected("tool_call"),
    )
    assert "groundedness_langfuse" not in _scores(result)


def test_helpers():
    assert turn_actions(_expected("answer", "clarify")) == {0: "answer", 1: "clarify"}
    assert aggregate([1.0, 0.0]) == 0.5
