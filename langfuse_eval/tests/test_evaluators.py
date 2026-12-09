"""Tests for the deterministic code scores: required tools, arguments, budget, latency, tokens.

The comparison helpers are ports of ``evaluation/src/simxai_eval/scoring/deterministic.py``
(read-only source, cited in the implementation).
"""

from __future__ import annotations

from typing import Any

import pytest

from langfuse_eval.evaluators import BoolScore, NumScore, evaluate_case
from langfuse_eval.scenario import (
    ArgumentExpectation,
    BudgetSpec,
    CaseExpectedOutput,
    CaseInput,
    CaseInputTurn,
    CaseMetadata,
    ClarificationSpec,
    DatasetCase,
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
    tokens_total: int | None = None,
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
        tokens_total=tokens_total,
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


def score_case(item: DatasetCase, cases: CaseTranscript) -> dict[str, Any]:
    return scores_by_name(evaluate_case(item, cases))


def test_happy_path_emits_the_five_scores_without_tokens() -> None:
    cases = transcript(turn(calls=[call(result=prediction_result())], duration_ms=10.0))
    scores = evaluate_case(case(), cases)
    assert [score.name for score in scores] == [
        "required_tools_called",
        "arguments_correct",
        "clarification_behavior",
        "within_budget",
        "latency_ms",
    ]
    by_name = scores_by_name(scores)
    for name in (
        "required_tools_called",
        "arguments_correct",
        "clarification_behavior",
        "within_budget",
    ):
        assert by_name[name].value is True, name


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


def test_budget_breach_and_timeout_fail_within_budget() -> None:
    item = case(max_tool_calls=1)
    cases = transcript(turn(calls=[call(result=prediction_result()), call(result={})]))
    assert score_case(item, cases)["within_budget"].value is False
    cases = transcript(turn(ended="timeout"))
    assert score_case(case(), cases)["within_budget"].value is False


def test_latency_is_the_sum_of_the_turn_durations() -> None:
    cases = transcript(turn(duration_ms=120.0), turn(duration_ms=80.0))
    latency = score_case(case(), cases)["latency_ms"]
    assert isinstance(latency, NumScore)
    assert latency.value == 200.0


def test_latency_is_zero_for_parity_runs() -> None:
    scores = score_case(case(), transcript(turn(duration_ms=None)))
    assert scores["latency_ms"].value == 0


def test_tokens_total_sums_the_turns_that_recorded_usage() -> None:
    cases = transcript(turn(tokens_total=1200), turn(tokens_total=None), turn(tokens_total=300))
    tokens = score_case(case(), cases)["tokens_total"]
    assert isinstance(tokens, NumScore)
    assert tokens.value == 1500.0


def test_tokens_total_is_absent_without_usage() -> None:
    assert "tokens_total" not in score_case(case(), transcript(turn(), turn()))


# ---------------------------------------------------------------------------
# clarification_behavior
# ---------------------------------------------------------------------------


def test_clarification_required_but_tool_called_first() -> None:
    item = case(require_clarification=True, forbid_before=True, turn_actions=[(0, "clarify")])
    cases = transcript(turn(calls=[call(result=prediction_result())]))
    scores = score_case(item, cases)
    assert scores["clarification_behavior"].value is False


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


def test_bool_and_num_scores_expose_comments() -> None:
    scores = evaluate_case(case(), transcript(turn(tokens_total=5)))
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
