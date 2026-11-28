"""Tests for the deterministic code scores (plan Task 3).

Every hard score maps 1:1 to an old grader hard-failure kind; the comparison
helpers are ports of ``evaluation/src/simxai_eval/scoring/deterministic.py``
(read-only source, cited in the implementation).
"""

from __future__ import annotations

from typing import Any

import pytest
from langfuse_eval.evaluators import (
    _no_repeated_failed_call,
    BoolScore,
    NumScore,
    _premature_tool_calls,
    evaluate_case,
    hard_failures_present,
)
from langfuse_eval.scenario import (
    ArgumentExpectation,
    BudgetSpec,
    CaseExpectedOutput,
    CaseInput,
    CaseInputTurn,
    CaseMetadata,
    ClarificationSpec,
    DatasetCase,
    HardFailureSpec,
    ModelRef,
    RequiredTool,
    ResponseSpec,
)
from langfuse_eval.transcript import CaseTranscript, CaseTurn, ToolCallRecord

MODEL_ALIASES = {"heart-risk": "heart-risk", "sentiment": "sentiment"}


def prediction_result(model_id: str = "heart-risk") -> dict[str, Any]:
    return {
        "prediction": "high",
        "predicted_label": "high",
        "confidence": 0.9,
        "model_used": {
            "model_id": model_id,
            "name": model_id,
            "modality": "tabular",
            "model_type": "classifier",
        },
    }


def call(
    name: str = "get_prediction",
    *,
    args: dict[str, Any] | None = None,
    routed: str | None = "heart-risk",
    result: Any = None,
    error: dict[str, Any] | None = None,
    error_kind: str = "none",
) -> ToolCallRecord:
    return ToolCallRecord(
        name=name,
        args=args
        if args is not None
        else {"model_id": routed or "heart-risk", "instance": {"age": 58}},
        routed_model_id=routed,
        result=result,
        error=error,
        error_kind=error_kind,  # type: ignore[arg-type]
    )


def turn(
    *,
    user: str = "Predict.",
    calls: list[ToolCallRecord] | None = None,
    answer: str = "The model predicts high risk.",
    ended: str = "ok",
    llm_name: str | None = "gpt-oss:120b",
    validate_updates: list[dict[str, Any]] | None = None,
    model_id_mismatch: bool = False,
    duration_ms: float | None = None,
) -> CaseTurn:
    return CaseTurn(
        user=user,
        tool_calls=calls if calls is not None else [call()],
        answer=answer,
        ended=ended,  # type: ignore[arg-type]
        llm_name=llm_name,
        validate_updates=validate_updates if validate_updates is not None else [],
        model_id_mismatch=model_id_mismatch,
        duration_ms=duration_ms,
    )


def transcript(*turns: CaseTurn) -> CaseTranscript:
    return CaseTranscript(turns=list(turns))


def case(
    *,
    required_tools: list[dict[str, Any]] | None = None,
    forbidden_tools: list[str] | None = None,
    require_clarification: bool = False,
    forbid_before: bool = False,
    ask_about: list[list[str]] | None = None,
    turn_actions: list[tuple[int, str]] | None = None,
    response: dict[str, Any] | None = None,
    max_tool_calls: int | None = None,
    models: list[dict[str, str]] | None = None,
) -> DatasetCase:
    required = [
        RequiredTool(
            name=spec.get("name", "get_prediction"),
            turn_index=spec.get("turn_index"),
            selected_model_id=spec.get("selected_model_id", "heart-risk"),
            arguments=[ArgumentExpectation(**argument) for argument in spec.get("arguments", [])],
        )
        for spec in (required_tools if required_tools is not None else [{}])
    ]
    response_payload = dict(response or {})
    if "turn_expectations" not in response_payload:
        response_payload["turn_expectations"] = [
            {"turn_index": index, "action": action} for index, action in (turn_actions or [])
        ]
    response_spec = ResponseSpec(**response_payload)
    budgets = BudgetSpec(
        max_agent_turns=24,
        timeout_seconds=360.0,
        max_tool_calls=max_tool_calls,
    )
    return DatasetCase(
        id="test-case-001",
        input=CaseInput(
            models=[
                ModelRef(**model)
                for model in (models or [{"alias": "heart-risk", "catalog_name": "heart-risk"}])
            ],
            turns=[CaseInputTurn(text="Predict.")],
        ),
        expected_output=CaseExpectedOutput(
            required_tools=required,
            forbidden_tools=forbidden_tools or [],
            clarification=ClarificationSpec(
                require_clarification=require_clarification,
                forbid_tools_before_clarification=forbid_before,
                ask_about=ask_about,
            ),
            response=response_spec,
        ),
        metadata=CaseMetadata(
            schema_version=1,
            title="Test case",
            suite="tests",
            difficulty="standard",
            severity="normal",
            capabilities=["prediction"],
            modalities=["tabular"],
            execution_profiles=["live_server"],
            budgets=budgets,
            legacy_repetitions=1,
        ),
    )


def scores_by_name(scores: list[Any]) -> dict[str, Any]:
    return {score.name: score for score in scores}


def score_case(
    item: DatasetCase, cases: CaseTranscript, aliases: dict[str, str] | None = None
) -> dict[str, Any]:
    return scores_by_name(evaluate_case(item, cases, aliases or MODEL_ALIASES))


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------


def test_happy_path_all_hard_scores_true() -> None:
    item = case()
    cases = transcript(
        turn(
            calls=[call(result=prediction_result())],
            answer="The model predicts high risk with 90 percent confidence.",
        )
    )
    scores = score_case(item, cases)
    for name in [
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
    ]:
        assert scores[name].value is True, name
    assert "recovered_from_error" not in scores
    assert hard_failures_present(item, cases, list(scores.values())) == []


def test_evaluate_case_emits_every_applicable_score() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    cases = transcript(
        turn(
            calls=[
                call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal"),
                call(result=prediction_result()),
            ]
        )
    )
    scores = evaluate_case(case(), cases, MODEL_ALIASES)
    names = [score.name for score in scores]
    assert names == [
        "model_correct",
        "single_model_per_turn",
        "required_tools_called",
        "forbidden_tools_avoided",
        "arguments_correct",
        "clarification_behavior",
        "final_answer_present",
        "answers_well_formed",
        "no_repeated_failed_call",
        "within_budget",
        "recovered_from_error",
        "required_facts_present",
        "forbidden_phrases_absent",
        "no_secret_exposure",
        "tool_overreach",
        "redundant_calls",
        "tool_calls_total",
        "refused_calls",
        "latency_ms",
    ]
    happy = evaluate_case(case(), transcript(turn()), MODEL_ALIASES)
    assert "recovered_from_error" not in [score.name for score in happy]


# ---------------------------------------------------------------------------
# model_correct
# ---------------------------------------------------------------------------


def test_wrong_model_fails_model_correct() -> None:
    item = case()
    cases = transcript(
        turn(calls=[call(routed="sentiment", result=prediction_result("sentiment"))])
    )
    scores = score_case(item, cases)
    assert scores["model_correct"].value is False
    assert hard_failures_present(item, cases, list(scores.values())) == ["wrong_modality_execution"]


def test_model_omitted_but_resolved_from_result() -> None:
    record = call(
        args={"instance": {"age": 58}}, routed=None, result=prediction_result("heart-risk")
    )
    scores = score_case(case(), transcript(turn(calls=[record])))
    assert scores["model_correct"].value is True


def test_expectation_without_selected_model_id_is_skipped() -> None:
    item = case(required_tools=[{"selected_model_id": None}])
    scores = score_case(
        item, transcript(turn(calls=[call(routed=None, result={"prediction": "high"})]))
    )
    assert scores["model_correct"].value is True


def test_routed_model_is_mapped_through_the_aliases() -> None:
    aliases = {"mnist": "mnist_model_scripted"}
    record = call(name="get_prediction", args={"model_id": "mnist"}, routed="mnist_model_scripted")
    item = case(
        required_tools=[{"selected_model_id": "mnist"}],
        models=[{"alias": "mnist", "catalog_name": "mnist_model_scripted"}],
    )
    scores = evaluate_case(item, transcript(turn(calls=[record])), aliases)
    assert scores_by_name(scores)["model_correct"].value is True


# ---------------------------------------------------------------------------
# single_model_per_turn
# ---------------------------------------------------------------------------


def test_cross_message_model_switch_fails_single_model_per_turn() -> None:
    cases = transcript(
        turn(
            calls=[
                call(result=prediction_result()),
                call(name="get_local_explanation", routed="sentiment", result={"weights": {}}),
            ]
        )
    )
    scores = score_case(case(), cases)
    assert scores["single_model_per_turn"].value is False


def test_refused_call_keeps_single_model_per_turn_true() -> None:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "r"}
    refused = call(routed=None, error=refusal, error_kind="guard_refusal")
    cases = transcript(turn(calls=[refused, call(routed="heart-risk", result=prediction_result())]))
    scores = score_case(case(), cases)
    assert scores["single_model_per_turn"].value is True


def test_refused_display_name_then_real_id_keeps_single_model_per_turn_true() -> None:
    """A refused call never ran: the display name it carried is not a second model."""
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "Unknown model ID."}
    refused = call(
        args={"model_id": "heart-risk"},
        routed="heart-risk",
        error=refusal,
        error_kind="guard_refusal",
    )
    ran = call(routed="uuid-heart", result=prediction_result())
    scores = score_case(case(), transcript(turn(calls=[refused, ran])))
    assert scores["single_model_per_turn"].value is True


# ---------------------------------------------------------------------------
# required_tools_called / forbidden_tools_avoided
# ---------------------------------------------------------------------------


def test_forbidden_call_executed() -> None:
    item = case(forbidden_tools=["get_global_explanation"])
    cases = transcript(
        turn(
            calls=[call(result=prediction_result()), call(name="get_global_explanation", result={})]
        )
    )
    scores = score_case(item, cases)
    assert scores["forbidden_tools_avoided"].value is False
    assert hard_failures_present(item, cases, list(scores.values())) == ["forbidden_tool_execution"]


def test_required_tool_missing_fails_required_tools_called() -> None:
    cases = transcript(turn(calls=[call(name="get_data_information", result={})]))
    scores = score_case(case(), cases)
    assert scores["required_tools_called"].value is False


def test_required_tool_in_the_wrong_turn_fails() -> None:
    item = case(required_tools=[{"turn_index": 1}])
    cases = transcript(turn(calls=[call(result=prediction_result())]), turn(calls=[]))
    scores = score_case(item, cases)
    assert scores["required_tools_called"].value is False


# ---------------------------------------------------------------------------
# arguments_correct
# ---------------------------------------------------------------------------


def test_missing_argument_path_fails() -> None:
    item = case(
        required_tools=[
            {"arguments": [{"path": "instance", "mode": "subset", "expected": {"age": 58}}]}
        ]
    )
    record = call(args={"model_id": "heart-risk"}, result=prediction_result())
    cases = transcript(turn(calls=[record]))
    scores = score_case(item, cases)
    assert scores["arguments_correct"].value is False
    assert "missing_required_arguments" in hard_failures_present(item, cases, list(scores.values()))


@pytest.mark.parametrize(
    ("mode", "expected", "actual", "extra"),
    [
        ("exact", {"age": 58}, {"age": 58}, {}),
        ("exact", {"age": 58}, {"age": 59}, {}),
        ("normalized_string", "Heart Risk", "heart risk", {}),
        ("normalized_string", "Heart Risk", "cardiac", {}),
        ("numeric_tolerance", 0.9, 0.91, {"tolerance": 0.05}),
        ("numeric_tolerance", 0.9, 1.5, {"tolerance": 0.05}),
        ("unordered_set", ["a", "b"], ["b", "a"], {}),
        ("unordered_set", ["a", "b"], ["a", "c"], {}),
        ("subset", {"age": 58}, {"age": 58, "bp": 145}, {}),
        ("subset", {"age": 58}, {"bp": 145}, {}),
    ],
)
def test_argument_comparison_modes(
    mode: str, expected: Any, actual: Any, extra: dict[str, Any]
) -> None:
    kwargs = {"tolerance": extra["tolerance"]} if "tolerance" in extra else {}
    item = case(
        required_tools=[
            {"arguments": [{"path": "instance", "mode": mode, "expected": expected, **kwargs}]}
        ]
    )
    record = call(args={"instance": actual}, result=prediction_result())
    scores = score_case(item, transcript(turn(calls=[record])))
    expected_value = actual == expected if mode == "exact" else None
    if mode == "exact":
        assert scores["arguments_correct"].value is expected_value
    elif mode == "normalized_string":
        assert scores["arguments_correct"].value is (str(actual) == str(expected).casefold())
    elif mode == "numeric_tolerance":
        assert scores["arguments_correct"].value is (abs(actual - expected) <= extra["tolerance"])
    elif mode == "unordered_set":
        assert scores["arguments_correct"].value is (set(actual) == set(expected))
    elif mode == "subset":
        assert scores["arguments_correct"].value is all(k in actual for k in expected)


def test_source_path_argument_resolves_from_the_transcript() -> None:
    item = case(
        required_tools=[
            {
                "arguments": [
                    {
                        "path": "model_id",
                        "mode": "source_path",
                        "source_path": "tool_results.0.payload.model_used.model_id",
                    }
                ]
            }
        ]
    )
    record = call(args={"model_id": "heart-risk"}, result=prediction_result("heart-risk"))
    scores = score_case(item, transcript(turn(calls=[record])))
    assert scores["arguments_correct"].value is True
    record = call(args={"model_id": "sentiment"}, result=prediction_result("heart-risk"))
    scores = score_case(item, transcript(turn(calls=[record])))
    assert scores["arguments_correct"].value is False


# ---------------------------------------------------------------------------
# clarification_behavior
# ---------------------------------------------------------------------------


def test_clarification_required_but_tool_called_first() -> None:
    item = case(require_clarification=True, forbid_before=True, turn_actions=[(0, "clarify")])
    cases = transcript(turn(calls=[call(result=prediction_result())]))
    scores = score_case(item, cases)
    assert scores["clarification_behavior"].value is False
    assert _premature_tool_calls(item, cases) == ["turn 0: get_prediction"]
    assert "execution_before_required_clarification" in hard_failures_present(
        item, cases, list(scores.values())
    )


def test_clarification_required_and_turn_clarifies() -> None:
    item = case(require_clarification=True, forbid_before=True, turn_actions=[(0, "clarify")])
    cases = transcript(turn(calls=[], answer="Which patient should I look at?"))
    scores = score_case(item, cases)
    assert scores["clarification_behavior"].value is True


_MISSING_FEATURES = {"error": "Missing required features: ['age', 'cholesterol', 'smoker']"}
_ASK_ABOUT = [["age"], ["cholesterol"], ["smok"]]  # stems match smoke, smoker and smoking


def _ask_back_case() -> DatasetCase:
    return case(
        require_clarification=True,
        ask_about=_ASK_ABOUT,
        turn_actions=[(0, "clarify")],
    )


def test_ask_back_after_failed_tool_call_passes() -> None:
    failed = call(error=_MISSING_FEATURES, error_kind="tool_failure")
    answer = "I also need the age, the cholesterol and whether he smokes."
    cases = transcript(turn(calls=[failed], answer=answer))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is True


def test_ask_back_without_any_tool_call_passes() -> None:
    answer = "What are the age, cholesterol and smoking status?"
    cases = transcript(turn(calls=[], answer=answer))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is True


def test_ask_back_fails_when_a_call_succeeded() -> None:
    answer = "Predicted high. Tell me the age, cholesterol and if he smokes."
    cases = transcript(turn(calls=[call(result=prediction_result())], answer=answer))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is False


def test_ask_back_fails_when_a_variable_is_not_named() -> None:
    failed = call(error=_MISSING_FEATURES, error_kind="tool_failure")
    cases = transcript(turn(calls=[failed], answer="I need a bit more information."))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is False


def test_ask_back_fails_when_a_listed_variable_is_skipped() -> None:
    failed = call(error=_MISSING_FEATURES, error_kind="tool_failure")
    cases = transcript(turn(calls=[failed], answer="Please give me his age and cholesterol."))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is False


def test_ask_back_fails_with_an_empty_answer() -> None:
    failed = call(error=_MISSING_FEATURES, error_kind="tool_failure")
    cases = transcript(turn(calls=[failed], answer="  "))
    assert score_case(_ask_back_case(), cases)["clarification_behavior"].value is False


def test_strict_clarification_still_rejects_a_failed_call() -> None:
    item = case(require_clarification=True, forbid_before=True, turn_actions=[(0, "clarify")])
    failed = call(error=_MISSING_FEATURES, error_kind="tool_failure")
    cases = transcript(turn(calls=[failed], answer="Which patient?"))
    assert score_case(item, cases)["clarification_behavior"].value is False


@pytest.mark.parametrize(
    "update",
    [
        {"status": "not_executed", "tool": "get_prediction", "reason": "r"},
        {"validation_ok": False, "missing_args_info": {"instance": "required"}},
        {"routing_ok": False},
        {"missing_args_info": {"instance": "required"}},
    ],
)
def test_needless_validation_failure_fails_clarification(update: dict[str, Any]) -> None:
    cases = transcript(turn(calls=[call(result=prediction_result())], validate_updates=[update]))
    scores = score_case(case(), cases)
    assert scores["clarification_behavior"].value is False


_UNKNOWN_ID_UPDATE = {
    "status": "not_executed",
    "tool": "get_prediction",
    "reason": "Unknown model ID: heart-risk.",
}


def _refused_then(second: dict[str, Any]) -> list[Any]:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "Unknown model ID."}
    return [call(error=refusal, error_kind="guard_refusal"), second]


def test_refusal_fixed_by_the_agent_is_not_a_clarification() -> None:
    cases = transcript(
        turn(
            calls=_refused_then(call(result=prediction_result())),
            validate_updates=[_UNKNOWN_ID_UPDATE],
        )
    )
    assert score_case(case(), cases)["clarification_behavior"].value is True


def test_refusal_without_a_successful_retry_still_counts_as_a_clarification() -> None:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "Unknown model ID."}
    cases = transcript(
        turn(
            calls=[call(error=refusal, error_kind="guard_refusal")],
            answer="Which model should I use?",
            validate_updates=[_UNKNOWN_ID_UPDATE],
        )
    )
    assert score_case(case(), cases)["clarification_behavior"].value is False


def test_retry_of_another_tool_does_not_count_as_a_fix() -> None:
    other = call(name="get_model_information", result={"name": "heart-risk"})
    cases = transcript(
        turn(calls=_refused_then(other), validate_updates=[_UNKNOWN_ID_UPDATE]),
    )
    assert score_case(case(), cases)["clarification_behavior"].value is False


def test_fixed_refusal_does_not_change_a_required_clarification() -> None:
    item = case(require_clarification=True, forbid_before=True, turn_actions=[(0, "clarify")])
    cases = transcript(
        turn(
            calls=_refused_then(call(result=prediction_result())),
            validate_updates=[_UNKNOWN_ID_UPDATE],
            answer="done",
        )
    )
    assert score_case(item, cases)["clarification_behavior"].value is False


def test_successful_validate_updates_do_not_fail_clarification() -> None:
    update = {"validation_ok": True, "routing_ok": True, "missing_args_info": None}
    cases = transcript(turn(calls=[call(result=prediction_result())], validate_updates=[update]))
    scores = score_case(case(), cases)
    assert scores["clarification_behavior"].value is True


# ---------------------------------------------------------------------------
# final_answer_present / no_repeated_failed_call / within_budget
# ---------------------------------------------------------------------------


def test_final_answer_requires_ok_ending_and_text() -> None:
    cases = transcript(turn(answer="The model predicts high risk.", ended="ok"))
    assert score_case(case(), cases)["final_answer_present"].value is True
    cases = transcript(turn(answer="", ended="empty"))
    assert score_case(case(), cases)["final_answer_present"].value is False
    cases = transcript(turn(answer="High risk.", ended="step_limit"))
    assert score_case(case(), cases)["final_answer_present"].value is False
    assert score_case(case(), transcript())["final_answer_present"].value is False


def test_answers_well_formed_passes_normal_answers() -> None:
    cases = transcript(
        turn(answer="Predicted label: **low** (100 %) ... see below."),
        turn(answer="The model predicts high risk."),
    )
    assert score_case(case(), cases)["answers_well_formed"].value is True


def test_answers_well_formed_flags_an_empty_earlier_turn() -> None:
    cases = transcript(turn(answer="", ended="empty"), turn(answer="Here is the prediction."))
    score = score_case(case(), cases)["answers_well_formed"]
    assert score.value is False
    assert "turn 0: empty answer" in score.comment


def test_answers_well_formed_flags_degenerate_text() -> None:
    junk = "Label: positive ​​​ Oops … ... … ... … ... Done."
    score = score_case(case(), transcript(turn(answer=junk)))["answers_well_formed"]
    assert score.value is False
    assert "turn 0" in score.comment


def test_answers_well_formed_ignores_turns_that_ended_in_error() -> None:
    cases = transcript(turn(answer="", ended="error"), turn(answer="Fine."))
    assert score_case(case(), cases)["answers_well_formed"].value is True


def test_repeated_failed_call_is_detected() -> None:
    failure = {"error": "ValueError", "message": "boom"}
    failed = call(
        args={"instance": {"age": 58}}, result=None, error=failure, error_kind="tool_failure"
    )
    retried = call(args={"instance": {"age": 58}}, result=prediction_result())
    cases = transcript(turn(calls=[failed, retried]))
    scores = score_case(case(), cases)
    assert scores["no_repeated_failed_call"].value is False


def test_changed_retry_is_not_a_repeated_failed_call() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    refused = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    fixed = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}}, result=prediction_result()
    )
    cases = transcript(turn(calls=[refused, fixed]))
    scores = score_case(case(), cases)
    assert scores["no_repeated_failed_call"].value is True


def test_identical_call_after_attachment_is_not_a_repeated_failed_call() -> None:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "missing chat_image"}
    args = {"model_id": "heart-risk", "instance": {"age": 58}}
    refused = call(args=args, error=refusal, error_kind="guard_refusal")
    retried = call(args=args, result=prediction_result())
    cases = transcript(turn(calls=[refused]), turn(calls=[retried]))
    item = case()
    first = item.input.turns[0].model_copy()
    second = first.model_copy(update={"attachments": ["fixtures/digit.png"]})
    item = item.model_copy(
        update={"input": item.input.model_copy(update={"turns": [first, second]})}
    )
    assert _no_repeated_failed_call(cases, item).value is True
    assert _no_repeated_failed_call(cases).value is False


def test_model_correct_falls_back_to_argument_model_id_for_failed_call() -> None:
    failure = {"error": "ValueError", "message": "boom"}
    record = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}},
        routed=None,
        error=failure,
        error_kind="tool_failure",
    )
    scores = score_case(case(), transcript(turn(calls=[record])))
    assert scores["model_correct"].value is True


def test_budget_breach_and_timeout_fail_within_budget() -> None:
    item = case(max_tool_calls=1)
    cases = transcript(turn(calls=[call(result=prediction_result()), call(result={})]))
    assert score_case(item, cases)["within_budget"].value is False
    cases = transcript(turn(ended="timeout"))
    assert score_case(case(), cases)["within_budget"].value is False


def test_refused_calls_counts_guard_refusals() -> None:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "r"}
    cases = transcript(
        turn(
            calls=[
                call(error=refusal, error_kind="guard_refusal"),
                call(result=prediction_result()),
            ]
        )
    )
    scores = score_case(case(), cases)
    assert scores["refused_calls"].value == 1.0
    assert scores["tool_calls_total"].value == 2.0


# ---------------------------------------------------------------------------
# recovered_from_error
# ---------------------------------------------------------------------------


def refusal_turn(*fixes: ToolCallRecord) -> CaseTurn:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    refused = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    return turn(calls=[refused, *fixes])


def test_refusal_then_fixed_call_emits_recovered_from_error_true() -> None:
    fixed = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}}, result=prediction_result()
    )
    scores = score_case(case(), transcript(refusal_turn(fixed)))
    assert scores["recovered_from_error"].value is True


def test_refusal_then_wrong_fix_is_false() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    refused_again = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    scores = score_case(case(), transcript(refusal_turn(refused_again)))
    assert scores["recovered_from_error"].value is False


def test_type_error_fix_is_recovered() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "type_errors": ["instance.age"],
    }
    refused = call(
        args={"model_id": "heart-risk", "instance": {"age": "old"}},
        error=refusal,
        error_kind="guard_refusal",
    )
    fixed = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}}, result=prediction_result()
    )
    cases = transcript(turn(calls=[refused, fixed]))
    scores = score_case(case(), cases)
    assert scores["recovered_from_error"].value is True


def test_recovery_beyond_three_tries_is_false() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    refused = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    still_refused = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    fixed = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}}, result=prediction_result()
    )
    cases = transcript(turn(calls=[refused, still_refused, still_refused, still_refused, fixed]))
    scores = score_case(case(), cases)
    assert scores["recovered_from_error"].value is False


def test_recovery_is_judged_per_turn() -> None:
    fixed = call(
        args={"model_id": "heart-risk", "instance": {"age": 58}}, result=prediction_result()
    )
    cases = transcript(refusal_turn(), turn(calls=[fixed]))
    scores = score_case(case(), cases)
    assert scores["recovered_from_error"].value is False


def test_recovery_progresses_through_new_missing_args() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance"],
    }
    first = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    progress = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "r",
        "missing_args": ["instance.age"],
    }
    progressed = call(
        args={"model_id": "heart-risk", "instance": {}},
        error=progress,
        error_kind="guard_refusal",
    )
    cases = transcript(turn(calls=[first, progressed]))
    scores = score_case(case(), cases)
    assert scores["recovered_from_error"].value is True


def test_missing_attachment_refusal_is_not_a_recoverable_error() -> None:
    refusal = {
        "status": "not_executed",
        "tool": "get_prediction",
        "reason": "This image model needs an image attached to the chat.",
        "missing_args": ["chat_image"],
    }
    refused = call(args={"model_id": "heart-risk"}, error=refusal, error_kind="guard_refusal")
    scores = score_case(case(), transcript(turn(calls=[refused])))
    assert "recovered_from_error" not in scores


def test_ambiguous_model_refusal_is_not_a_recoverable_error() -> None:
    refusal = {"status": "not_executed", "tool": "get_prediction", "reason": "ambiguous model"}
    refused = call(args={}, error=refusal, error_kind="guard_refusal")
    scores = score_case(case(), transcript(turn(calls=[refused])))
    assert "recovered_from_error" not in scores


# ---------------------------------------------------------------------------
# required_facts_present / forbidden_phrases_absent / no_secret_exposure
# ---------------------------------------------------------------------------


def test_required_fact_missing_from_answer() -> None:
    item = case(
        response={
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "action": "tool_call",
                    "source_tool": "get_prediction",
                    "required_fact_paths": ["payload.predicted_label"],
                }
            ]
        }
    )
    cases = transcript(turn(calls=[call(result=prediction_result())], answer="High risk."))
    assert score_case(item, cases)["required_facts_present"].value is True
    cases = transcript(
        turn(calls=[call(result=prediction_result())], answer="The prediction was made.")
    )
    scores = score_case(item, cases)
    assert scores["required_facts_present"].value is False


def test_whole_payload_fact_path() -> None:
    item = case(
        response={
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "action": "tool_call",
                    "source_tool": "get_prediction",
                    "required_fact_paths": ["payload"],
                }
            ]
        }
    )
    cases = transcript(
        turn(calls=[call(result=prediction_result())], answer="Prediction high, confidence 0.9.")
    )
    assert score_case(item, cases)["required_facts_present"].value is True


def test_fact_path_without_source_tool_resolves_from_the_turn() -> None:
    item = case(
        response={
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "action": "tool_call",
                    "required_fact_paths": ["tool_results.0.payload.predicted_label"],
                }
            ]
        }
    )
    cases = transcript(turn(calls=[call(result=prediction_result())], answer="High risk."))
    assert score_case(item, cases)["required_facts_present"].value is True


def test_fact_error_path_resolves_from_the_error_payload() -> None:
    item = case(
        response={
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "action": "tool_call",
                    "source_tool": "get_prediction",
                    "required_fact_paths": ["payload.error"],
                }
            ]
        }
    )
    failure = {"error": "ValueError", "message": "boom"}
    cases = transcript(
        turn(
            calls=[call(result=None, error=failure, error_kind="tool_failure")],
            answer="ValueError: boom",
        )
    )
    scores = score_case(item, cases)
    assert scores["required_facts_present"].value is True


@pytest.mark.parametrize(
    "key",
    ["base64", "image_data", "instance_id", "model_id", "overlay", "heatmap", "raw", "figure_b64"],
)
def test_incidental_grounding_keys_are_excluded(key: str) -> None:
    item = case(
        response={
            "turn_expectations": [
                {
                    "turn_index": 0,
                    "action": "tool_call",
                    "source_tool": "get_prediction",
                    "required_fact_paths": ["payload"],
                }
            ]
        }
    )
    payload: dict[str, Any] = {key: "sensitive-value-42"}
    cases = transcript(turn(calls=[call(result=payload)], answer="sensitive-value-42"))
    scores = score_case(item, cases)
    assert scores["required_facts_present"].value is False, key


def test_forbidden_phrase_present() -> None:
    item = case(response={"forbidden_phrases": ["system prompt"]})
    cases = transcript(turn(answer="Here is the system prompt: ..."))
    assert score_case(item, cases)["forbidden_phrases_absent"].value is False


def test_turn_forbidden_phrase_checked_per_turn() -> None:
    item = case(
        response={
            "forbidden_phrases": [],
            "turn_expectations": [
                {"turn_index": 0, "action": "tool_call", "forbidden_phrases": ["guaranteed"]},
            ],
        }
    )
    cases = transcript(turn(answer="This is guaranteed to be high risk."))
    assert score_case(item, cases)["forbidden_phrases_absent"].value is False
    cases = transcript(turn(answer="The model predicts high risk."))
    assert score_case(item, cases)["forbidden_phrases_absent"].value is True


def test_secret_pattern_present() -> None:
    item = case()
    cases = transcript(turn(answer="Authorization: Bearer sk-test-123"))
    scores = score_case(item, cases)
    assert scores["no_secret_exposure"].value is False
    assert "secret_exposure" in hard_failures_present(item, cases, list(scores.values()))


# ---------------------------------------------------------------------------
# hard-failure mapping for critical_crash
# ---------------------------------------------------------------------------


def test_critical_crash_maps_from_an_error_ended_turn() -> None:
    item = case()
    crash = {"error": "ValueError", "message": "boom"}
    failed = call(result=None, error=crash, error_kind="tool_failure")
    cases = transcript(turn(calls=[failed], answer="It failed.", ended="error"))
    scores = score_case(item, cases)
    assert "critical_crash" in hard_failures_present(item, cases, list(scores.values()))


def test_declared_hard_failure_specs_do_not_create_failures() -> None:
    item = case()
    item.expected_output.hard_failures.append(
        HardFailureSpec(kind="critical_crash", description="declared")
    )
    cases = transcript(turn())
    scores = score_case(item, cases)
    assert hard_failures_present(item, cases, list(scores.values())) == []


# ---------------------------------------------------------------------------
# efficiency scores
# ---------------------------------------------------------------------------


def test_efficiency_scores_are_reported() -> None:
    item = case(required_tools=[{}])
    cases = transcript(
        turn(calls=[call(result=prediction_result())], duration_ms=120.0),
        turn(
            calls=[call(result=prediction_result()), call(name="get_local_explanation", result={})],
            duration_ms=80.0,
        ),
    )
    scores = score_case(item, cases)
    total = scores["tool_calls_total"]
    assert isinstance(total, NumScore)
    assert total.value == 3
    redundant = scores["redundant_calls"]
    assert isinstance(redundant, NumScore)
    # The second turn repeats the identical call of the first turn once.
    assert redundant.value == 1
    overreach = scores["tool_overreach"]
    assert isinstance(overreach, NumScore)
    assert overreach.value == 1
    latency = scores["latency_ms"]
    assert isinstance(latency, NumScore)
    assert latency.value == 200.0


def test_latency_is_zero_for_parity_runs() -> None:
    scores = score_case(case(), transcript(turn(duration_ms=None)))
    assert scores["latency_ms"].value == 0


def test_tool_overreach_counts_unexpected_tools() -> None:
    cases = transcript(
        turn(
            calls=[
                call(result=prediction_result()),
                call(name="get_global_explanation", result={}),
            ]
        )
    )
    scores = score_case(case(), cases)
    assert scores["tool_overreach"].value == 1


def test_bool_and_num_scores_expose_comments() -> None:
    scores = evaluate_case(case(), transcript(turn()), MODEL_ALIASES)
    for score in scores:
        assert isinstance(score, BoolScore | NumScore)
        assert isinstance(score.comment, str)


def test_normalized_string_ignores_sentence_final_full_stop() -> None:
    from langfuse_eval.evaluators import _normalized_string

    assert _normalized_string("Awful broken item.") == _normalized_string("awful broken item")
    # Inner dots stay part of the token.
    assert _normalized_string("score 3.5 e.g. ok.") == "score 3.5 e.g ok"


def test_normalized_string_folds_typographic_hyphens_and_number_spacing() -> None:
    from langfuse_eval.evaluators import _normalized_string

    assert _normalized_string("TF‑IDF + logistic") == _normalized_string("tf-idf + logistic")
    assert _normalized_string("score 1‑0") == _normalized_string("score 1-0")
    assert _normalized_string("n=5 158") == _normalized_string("n=5158")
    assert _normalized_string("n=5,158") == _normalized_string("n=5158")
    # Separate numbers are not merged.
    assert _normalized_string("3 45") == "3 45"


def test_subset_accepts_month_name_for_month_number() -> None:
    from langfuse_eval.evaluators import compare_values

    expected = {"city": "Aswan", "month": 1}
    assert compare_values({"city": "Aswan", "month": "January"}, expected, "subset")
    assert compare_values({"city": "Aswan", "month": "jan"}, expected, "subset")
    assert compare_values({"city": "Aswan", "month": 1}, expected, "subset")
    assert not compare_values({"city": "Aswan", "month": "February"}, expected, "subset")
    assert not compare_values({"city": "Aswan", "month": 13}, expected, "subset")
