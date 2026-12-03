"""correctness judge: reference is read from tool results, then Langfuse's template compares."""

from __future__ import annotations

import json

from langfuse_eval.correctness import (
    CHECK_CORRECTNESS_TEMPLATE,
    REFERENCE_SYSTEM,
    SCORE_NAME,
    build_check_prompt,
    make_correctness_item_evaluator,
)


def _case(answer: str, calls: list[dict]) -> dict:
    return {
        "input": {"turns": [{"text": "why high risk?"}]},
        "output": {
            "transcript": {"turns": [{"user": "q", "answer": answer, "tool_calls": calls}]}
        },
        "expected_output": {},
        "metadata": {},
    }


CALL = {"name": "get_local_explanation", "args": {}, "result": {"top": "age", "n": 0.31}}


def _run(evaluator, case):
    return evaluator(**case)


def test_reference_comes_from_tool_results_and_never_sees_the_answer():
    seen = []

    def call(system, user):
        seen.append((system, user))
        return "- age pushes towards high risk (0.31)" if system == REFERENCE_SYSTEM else "true ok"

    out = _run(make_correctness_item_evaluator(call=call), _case("SECRET-ANSWER", [CALL]))
    assert out[0]["name"] == SCORE_NAME and out[0]["value"] == "true"
    assert "0.31" in seen[0][1] and "SECRET-ANSWER" not in seen[0][1]
    assert "age pushes towards high risk" in seen[1][1] and "SECRET-ANSWER" in seen[1][1]
    assert "reference: - age pushes" in out[0]["comment"]


def test_false_verdict_is_kept():
    def call(system, user):
        return "- age is the top feature" if system == REFERENCE_SYSTEM else "false wrong label"

    assert _run(make_correctness_item_evaluator(call=call), _case("x", [CALL]))[0]["value"] == (
        "false"
    )


def test_no_tool_call_or_no_usable_result_gives_no_score():
    calls = []

    def call(system, user):
        calls.append(system)
        return "NONE"

    evaluator = make_correctness_item_evaluator(call=call)
    assert _run(evaluator, _case("hi", [])) == []
    assert calls == []  # no tool results: the judge is not even asked
    assert _run(evaluator, _case("hi", [CALL])) == []  # the reference step said NONE


def test_judge_failure_is_an_error_not_a_pass():
    def call(system, user):
        raise RuntimeError("gateway down")

    out = _run(make_correctness_item_evaluator(call=call), _case("x", [CALL]))
    assert out[0]["value"] == "error" and "gateway down" in out[0]["comment"]


def test_reasons_log_keeps_the_reference(tmp_path):
    path = tmp_path / "r.jsonl"

    def call(system, user):
        return "- fact" if system == REFERENCE_SYSTEM else "true fine"

    _run(make_correctness_item_evaluator(call=call, reasons_path=path), _case("x", [CALL]))
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["reference"] == "- fact" and record["verdict"] == "true"


def test_template_is_filled_even_when_texts_contain_braces():
    prompt = build_check_prompt('answer {"a": 1}', "ref {x}")
    assert 'Actual assistant output: answer {"a": 1}' in prompt
    assert "Expected output: ref {x}" in prompt
    assert "{assistant_output}" not in prompt
    assert "semantic-equivalence evaluator" in CHECK_CORRECTNESS_TEMPLATE


def _pinned_case(answers: list[str], pins: list[dict]) -> dict:
    return {
        "input": {"turns": [{"text": "q"} for _ in answers]},
        "output": {
            "transcript": {
                "turns": [{"user": "q", "answer": a, "tool_calls": []} for a in answers]
            }
        },
        "expected_output": {"response": {"turn_expectations": pins}},
        "metadata": {},
    }


def test_pinned_expectation_is_compared_per_turn():
    seen = []

    def call(system, user):
        seen.append(user)
        return "false it says Highway" if "Highway" in user.split("Actual assistant output:")[1].split("Expected output:")[0] else "true matches"

    case = _pinned_case(
        ["It is Residential.", "OK, Highway then."],
        [
            {"turn_index": 0, "action": "tool_call", "expected_answer": "Predicted label: Residential."},
            {"turn_index": 1, "action": "answer", "expected_answer": "Keeps Residential."},
        ],
    )
    scores = {s["name"]: s["value"] for s in _run(make_correctness_item_evaluator(call=call), case)}
    assert scores == {SCORE_NAME: "false", "correctness_turn_0": "true", "correctness_turn_1": "false"}
    assert len(seen) == 2  # one judge call per pinned turn, never a reference-writing call


def test_not_pinned_and_unexpected_turns_are_skipped_or_failed():
    calls = []

    def call(system, user):
        calls.append(user)
        return "true ok"

    case = _pinned_case(
        ["a"],
        [
            {"turn_index": 0, "action": "answer", "expected_answer": "NOT PINNED - reviewer to fill in."},
        ],
    )
    # nothing pinned -> falls back to the tool-result mode, which has no tool results -> no score
    assert _run(make_correctness_item_evaluator(call=call), case) == []
    assert calls == []

    case = _pinned_case(
        ["a"],
        [{"turn_index": 0, "action": "answer", "expected_answer": "x"},
         {"turn_index": 3, "action": "answer", "expected_answer": "y"}],
    )
    scores = {s["name"]: s["value"] for s in _run(make_correctness_item_evaluator(call=call), case)}
    assert scores[SCORE_NAME] == "false"
    assert scores["correctness_turn_3"] == "false"


def test_empty_answer_fails_a_pinned_turn_and_judge_error_is_an_error():
    def boom(system, user):
        raise RuntimeError("down")

    case = _pinned_case(["", "text"], [
        {"turn_index": 0, "action": "answer", "expected_answer": "x"},
        {"turn_index": 1, "action": "answer", "expected_answer": "y"},
    ])
    scores = {s["name"]: s["value"] for s in _run(make_correctness_item_evaluator(call=boom), case)}
    assert scores["correctness_turn_0"] == "false"
    assert scores["correctness_turn_1"] == "error"
    assert scores[SCORE_NAME] == "error"
