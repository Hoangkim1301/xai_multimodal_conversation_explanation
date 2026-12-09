"""The completeness judge (no network: the judge is a fake)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from langfuse_eval.completeness import (
    make_completeness_item_evaluator,
    parse_asks,
)


def _reply(*covered: bool) -> str:
    asks = [{"ask": f"ask {i}", "covered": c, "reason": "r"} for i, c in enumerate(covered)]
    return json.dumps({"asks": asks})


class FakeJudge:
    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.users: list[str] = []

    def __call__(self, system: str, user: str, **_: Any) -> str:
        self.users.append(user)
        return self.replies.pop(0)


def _evaluator(judge: Any):
    return make_completeness_item_evaluator(
        model="m", base_url="http://x", api_key="k", judge=judge
    )


def _turn(answer: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"answer": answer, "tool_calls": calls or []}


def _scores(evaluations: list[Any]) -> dict[str, float]:
    return {e.name: e.value for e in evaluations}


def _expected(*actions: str) -> dict[str, Any]:
    return {
        "response": {
            "turn_expectations": [{"turn_index": i, "action": a} for i, a in enumerate(actions)]
        }
    }


def test_parse_asks_accepts_json_fences_and_rejects_the_rest():
    assert parse_asks(_reply(True, False)) == json.loads(_reply(True, False))["asks"]
    assert parse_asks("```json\n" + _reply(True) + "\n```") is not None
    assert parse_asks('{"asks": []}') == []
    assert parse_asks("true, all covered") is None
    assert parse_asks('{"asks": [{"ask": "x"}]}') is None  # covered missing
    assert parse_asks('{"asks": [{"ask": "x", "covered": "yes"}]}') is None


def test_score_is_the_fraction_of_asks_covered():
    judge = FakeJudge(_reply(True, True, False))
    result = _evaluator(judge)(
        input={"turns": [{"text": "predict, why, and what if age changes?"}]},
        output={"transcript": {"turns": [_turn("It is high because of BMI.")]}},
        expected_output=_expected("tool_call"),
    )
    assert _scores(result) == {"completeness": pytest.approx(2 / 3)}
    assert "2/3 asks covered; missed: ask 2" in result[0].comment


def test_multi_turn_mean_per_turn_scores_and_history_in_the_prompt():
    judge = FakeJudge(_reply(True), _reply(True, False))
    result = _evaluator(judge)(
        input={"turns": [{"text": "first q"}, {"text": "why? and also what else?"}]},
        output={"transcript": {"turns": [_turn("first a"), _turn("second a")]}},
        expected_output=_expected("answer", "answer"),
    )
    assert _scores(result) == {
        "completeness": 0.75,
        "completeness_turn_0": 1.0,
        "completeness_turn_1": 0.5,
    }
    assert "User: first q\nAgent: first a" in judge.users[1]


def test_empty_and_missing_turns_are_not_judged():
    judge = FakeJudge(_reply(True))
    result = _evaluator(judge)(
        input={"turns": [{"text": "q1"}, {"text": "q2"}, {"text": "q3"}]},
        output={"transcript": {"turns": [_turn(""), _turn("ok")]}},
        expected_output=_expected("answer", "answer", "answer"),
    )
    assert len(judge.users) == 1  # only turn 1: turn 0 has an empty answer, turn 2 is missing
    assert _scores(result) == {"completeness": 1.0, "completeness_turn_1": 1.0}


def test_clarify_turn_is_judged_with_the_missing_input_hint():
    judge = FakeJudge(_reply(True, False), _reply(True))
    expected = _expected("clarify", "answer")
    expected["clarification"] = {"ask_about": [["age"], ["smoke", "smoker"]]}
    result = _evaluator(judge)(
        input={"turns": [{"text": "explain"}, {"text": "why"}]},
        output={"transcript": {"turns": [_turn("what age?"), _turn("because")]}},
        expected_output=expected,
    )
    assert "<missing_input>\nage; smoke / smoker\n</missing_input>" in judge.users[0]
    assert "<missing_input>" not in judge.users[1]
    assert _scores(result) == {
        "completeness": 0.75,
        "completeness_turn_0": 0.5,
        "completeness_turn_1": 1.0,
    }


def test_message_with_no_ask_and_judge_failures_give_no_score():
    result = _evaluator(FakeJudge('{"asks": []}'))(
        input={"turns": [{"text": "thanks"}]},
        output={"transcript": {"turns": [_turn("you are welcome")]}},
        expected_output=_expected("answer"),
    )
    assert result == []

    def boom(*_: Any, **__: Any) -> str:
        raise RuntimeError("down")

    for judge in (boom, FakeJudge("not json")):
        result = _evaluator(judge)(
            input={"turns": [{"text": "q"}]},
            output={"transcript": {"turns": [_turn("a")]}},
            expected_output=_expected("answer"),
        )
        assert result == []


def test_credentials_are_required(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LLM_BASE_URL"):
        make_completeness_item_evaluator()
