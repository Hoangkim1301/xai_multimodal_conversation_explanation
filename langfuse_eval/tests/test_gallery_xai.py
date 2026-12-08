"""Per-turn gallery judges on XAI scenarios (no network: the judge is a fake)."""

from __future__ import annotations

from typing import Any

from langfuse_eval.gallery_xai import (
    aggregate,
    groundedness_context,
    make_xai_gallery_evaluator,
    turn_actions,
)


class FakeJudge:
    """Replies per metric (picked from the reply-format line) and records every prompt."""

    def __init__(self, correctness="true", groundedness="Grounded", relevance="Relevant"):
        self.replies = {
            "(true or false)": correctness,
            "Not grounded": groundedness,
            "Not relevant": relevance,
        }
        self.prompts: list[tuple[str, str]] = []

    def __call__(self, system: str, prompt: str, **_: Any) -> str:
        for marker, reply in self.replies.items():
            if marker in prompt.rsplit("\n\n", 1)[-1]:
                self.prompts.append((marker, prompt))
                return f"{reply}. fine."
        raise AssertionError("unknown metric prompt")

    def count(self, marker: str) -> int:
        return sum(1 for m, _ in self.prompts if m == marker)


def _evaluator(judge: FakeJudge, **kwargs: Any):
    return make_xai_gallery_evaluator(
        model="m", base_url="http://x", api_key="k", judge=judge, **kwargs
    )


def _turn(answer: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"answer": answer, "tool_calls": calls or []}


def _call(name: str, result: Any) -> dict[str, Any]:
    return {"name": name, "args": {}, "result": result}


def _expected(*turns: tuple[str, str]) -> dict[str, Any]:
    return {
        "response": {
            "turn_expectations": [
                {"turn_index": i, "action": action, "expected_answer": answer}
                for i, (action, answer) in enumerate(turns)
            ]
        }
    }


def _scores(evaluations: list[Any]) -> dict[str, float]:
    return {e.name: e.value for e in evaluations}


def test_single_turn_scores_and_no_per_turn_copies():
    judge = FakeJudge()
    result = _evaluator(judge)(
        input={"turns": [{"text": "accuracy?"}]},
        output={
            "transcript": {"turns": [_turn("0.99", [_call("get_model_performance", {"a": 1})])]}
        },
        expected_output=_expected(("tool_call", "accuracy 0.99")),
    )
    assert _scores(result) == {
        "correctness_langfuse": 1.0,
        "relevance_langfuse": 1.0,
        "groundedness_langfuse": 1.0,
    }


def test_correctness_is_pinned_per_turn_minimum_and_unpinned_is_skipped():
    judge = FakeJudge()
    output = {
        "transcript": {
            "turns": [
                _turn("a", [_call("t", 1)]),
                _turn("b", [_call("t", 2)]),
                _turn("c", [_call("t", 3)]),
            ]
        }
    }
    expected = _expected(
        ("tool_call", "pinned one"),
        ("tool_call", "NOT PINNED - reviewer to fill in."),
        ("tool_call", "pinned three"),
    )
    result = _evaluator(judge)(
        input={"turns": [{"text": "q"}] * 3}, output=output, expected_output=expected
    )
    assert judge.count("(true or false)") == 2  # the NOT PINNED turn is never judged
    names = _scores(result)
    assert names["correctness_langfuse"] == 1.0
    assert "correctness_langfuse_turn_1" not in names
    assert names["correctness_langfuse_turn_0"] == 1.0
    assert names["relevance_langfuse_turn_1"] == 1.0

    failing = FakeJudge(correctness="false")
    result = _evaluator(failing)(
        input={"turns": [{"text": "q"}] * 3}, output=output, expected_output=expected
    )
    assert _scores(result)["correctness_langfuse"] == 0.0


def test_pinned_turn_that_never_ran_scores_zero():
    judge = FakeJudge()
    result = _evaluator(judge)(
        input={"turns": [{"text": "q1"}, {"text": "q2"}]},
        output={"transcript": {"turns": [_turn("a", [_call("t", 1)])]}},
        expected_output=_expected(("tool_call", "one"), ("tool_call", "two")),
    )
    names = _scores(result)
    assert names["correctness_langfuse"] == 0.0
    assert names["correctness_langfuse_turn_1"] == 0.0
    assert names["correctness_langfuse_turn_0"] == 1.0


def test_clarify_turn_skips_groundedness_but_keeps_relevance():
    judge = FakeJudge()
    result = _evaluator(judge)(
        input={"turns": [{"text": "which one?"}]},
        output={"transcript": {"turns": [_turn("Which record do you mean?")]}},
        expected_output=_expected(("clarify", "Asks which record.")),
    )
    names = _scores(result)
    assert "groundedness_langfuse" not in names
    assert names["relevance_langfuse"] == 1.0
    assert judge.count("Not grounded") == 0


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
        expected_output=_expected(("answer", "States 0.9964.")),
    )
    assert _scores(result)["groundedness_langfuse"] == 1.0
    prompt = next(p for m, p in judge.prompts if m == "Not grounded")
    assert "0.9964" in prompt
    assert "Return model metrics." in prompt
    assert "penguins" in prompt


def test_groundedness_skipped_when_there_is_no_evidence_at_all():
    judge = FakeJudge()
    result = _evaluator(judge, model_catalog="registry")(
        input={"turns": [{"text": "hi, what can you do?"}]},
        output={"transcript": {"turns": [_turn("I explain classifiers.")]}},
        expected_output=_expected(("answer", "Describes the agent.")),
    )
    assert "groundedness_langfuse" not in _scores(result)


def test_tool_call_turn_context_has_this_turn_then_history_only():
    turns = [_turn("a", [_call("first", {"v": 1})]), _turn("b", [_call("second", {"v": 2})])]
    context = groundedness_context({"turns": [{}, {}]}, turns, 1, tool_descriptions="DESC")
    assert context.index("second") < context.index("first")
    assert "DESC" not in context  # this turn called a tool


def test_unlabelled_reply_gives_no_score():
    judge = FakeJudge(relevance="Maybe")
    result = _evaluator(judge)(
        input={"turns": [{"text": "q"}]},
        output={"transcript": {"turns": [_turn("a", [_call("t", 1)])]}},
        expected_output=_expected(("tool_call", "x")),
    )
    assert "relevance_langfuse" not in _scores(result)


def test_helpers():
    assert turn_actions(_expected(("answer", "x"), ("clarify", "y"))) == {
        0: "answer",
        1: "clarify",
    }
    assert aggregate("correctness_langfuse", [1.0, 0.0]) == 0.0
    assert aggregate("relevance_langfuse", [1.0, 0.0]) == 0.5
