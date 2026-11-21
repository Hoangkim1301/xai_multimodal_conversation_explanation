"""Tests for the per-turn transcript model and its two input adapters.

Adapter A replays live thread-state diffs (LangGraph ``threads.get_state``);
adapter B replays recorded canonical ``trace.jsonl`` events. Message shapes
mirror ``evaluation/src/simxai_eval/events.py`` (read-only reference) and the
agent middleware contract; see the Plan 3 task 2 definition.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from langfuse_eval.transcript import (
    STEP_LIMIT_MARKER,
    build_transcript_from_state,
    build_transcript_from_trace_events,
    is_step_limit_reply,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOT_EXECUTED_STATUS = "not_executed"

_KNOWN_MULTI_TURN_TRACE = (
    "runs/run-20260911T221929Z-extreme-d62b3f31/cases/case-20260911T221930-r1-b930a6fe/"
    "extreme-cross-modal-gauntlet-033/1/trace.jsonl"
)


def ai_message(
    content: Any,
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    llm_name: str | None = "gpt-oss:120b",
) -> dict[str, Any]:
    message: dict[str, Any] = {"type": "ai", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if llm_name is not None:
        message["additional_kwargs"] = {"metadata": {"llm_name": llm_name}}
    return message


def tool_message(call_id: str, name: str, content: Any) -> dict[str, Any]:
    if not isinstance(content, str):
        content = json.dumps(content)
    return {"type": "tool", "tool_call_id": call_id, "name": name, "content": content}


def refusal_payload(tool: str, *, missing: list[str] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "status": NOT_EXECUTED_STATUS,
        "tool": tool,
        "reason": "Required arguments are missing or invalid.",
        "instruction": "Fix the arguments and call the tool again.",
    }
    if missing:
        payload["missing_args"] = missing
    return payload


def prediction_payload(model_id: str) -> dict[str, Any]:
    return {
        "prediction": "high",
        "confidence": 0.9,
        "model_used": {
            "model_id": model_id,
            "name": "heart-risk",
            "modality": "tabular",
            "model_type": "classifier",
        },
    }


# ---------------------------------------------------------------------------
# Adapter A: live thread state
# ---------------------------------------------------------------------------


def test_happy_single_turn_with_tool_call_and_answer() -> None:
    after = [
        ai_message("What is the risk for this patient?"),
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_1",
                }
            ],
        ),
        tool_message("call_1", "get_prediction", prediction_payload("heart-risk")),
        ai_message("The model predicts high risk at 90 percent confidence."),
    ]
    transcript = build_transcript_from_state([], after, "What is the risk for this patient?")

    assert transcript.schema_version == 1
    assert len(transcript.turns) == 1
    turn = transcript.turns[0]
    assert turn.user == "What is the risk for this patient?"
    assert [call.name for call in turn.tool_calls] == ["get_prediction"]
    assert turn.tool_calls[0].args == {"model_id": "heart-risk", "instance": {"age": 58}}
    assert turn.tool_calls[0].routed_model_id == "heart-risk"
    assert turn.tool_calls[0].result == prediction_payload("heart-risk")
    assert turn.tool_calls[0].error is None
    assert turn.tool_calls[0].error_kind == "none"
    assert turn.answer == "The model predicts high risk at 90 percent confidence."
    assert turn.ended == "ok"
    assert turn.llm_name == "gpt-oss:120b"
    assert turn.validate_updates == []
    assert turn.model_id_mismatch is False


def test_consecutive_turns_share_state_and_only_new_messages_appear() -> None:
    first_turn = [
        ai_message("Predict this patient."),
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_1",
                }
            ],
        ),
        tool_message("call_1", "get_prediction", prediction_payload("heart-risk")),
        ai_message("High risk.", llm_name="first-model"),
    ]
    second_user = ai_message("And why?")
    second_turn = [
        second_user,
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_local_explanation",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_2",
                }
            ],
        ),
        tool_message("call_2", "get_local_explanation", prediction_payload("heart-risk")),
        ai_message("Because of cholesterol.", llm_name="second-model"),
    ]
    transcript = build_transcript_from_state(first_turn, first_turn + second_turn, "And why?")

    assert len(transcript.turns) == 1
    turn = transcript.turns[0]
    assert turn.user == "And why?"
    assert [call.name for call in turn.tool_calls] == ["get_local_explanation"]
    assert turn.tool_calls[0].args["instance"] == {"age": 58}
    assert turn.answer == "Because of cholesterol."
    assert turn.llm_name == "second-model"
    assert turn.ended == "ok"


def test_state_diff_falls_back_to_all_messages_when_prefix_breaks() -> None:
    earlier = [ai_message("Old answer that was trimmed away.")]
    later = [ai_message("Fresh answer after a state rewrite.")]
    transcript = build_transcript_from_state(earlier, later, "Explain again.")
    assert transcript.turns[0].answer == "Fresh answer after a state rewrite."


def test_guard_refusal_is_visible_with_guard_refusal_kind() -> None:
    refusal = refusal_payload("get_prediction", missing=["instance"])
    after = [
        ai_message("Predict this patient."),
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk"},
                    "id": "call_refused",
                }
            ],
        ),
        tool_message("call_refused", "get_prediction", refusal),
        ai_message("Could you give me the patient's values?"),
    ]
    transcript = build_transcript_from_state([], after, "Predict this patient.")
    turn = transcript.turns[0]
    assert len(turn.tool_calls) == 1
    call = turn.tool_calls[0]
    assert call.name == "get_prediction"
    assert call.error_kind == "guard_refusal"
    assert call.result is None
    assert call.error == refusal
    # Refused calls never ran: the routed model is the LLM's own choice.
    assert call.routed_model_id == "heart-risk"
    assert turn.validate_updates == [refusal]
    assert turn.ended == "ok"


def test_tool_failure_payload_marks_tool_failure() -> None:
    failure = {"error": "ValueError", "message": "invalid literal for int()"}
    after = [
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "explain_how_to_still_be_this",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_fail",
                }
            ],
        ),
        tool_message("call_fail", "explain_how_to_still_be_this", failure),
        ai_message("Something went wrong while explaining."),
    ]
    transcript = build_transcript_from_state([], after, "How is this still high risk?")
    call = transcript.turns[0].tool_calls[0]
    assert call.error_kind == "tool_failure"
    assert call.result is None
    assert call.error == failure


def test_model_used_disagreement_flags_the_turn() -> None:
    payload = prediction_payload("sentiment")
    payload["model_used"]["model_id"] = "sentiment"
    after = [
        ai_message(
            "",
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_mismatch",
                }
            ],
        ),
        tool_message("call_mismatch", "get_prediction", payload),
        ai_message("Answer."),
    ]
    transcript = build_transcript_from_state([], after, "Predict.")
    turn = transcript.turns[0]
    assert turn.model_id_mismatch is True
    assert turn.tool_calls[0].routed_model_id == "sentiment"


def test_successful_call_without_model_info_has_no_routed_model() -> None:
    after = [
        ai_message(
            "",
            tool_calls=[
                {"name": "get_model_information", "args": {"model_id": "heart-risk"}, "id": "c"}
            ],
        ),
        tool_message("c", "get_model_information", {"framework": "sklearn"}),
        ai_message("It is a sklearn model."),
    ]
    transcript = build_transcript_from_state([], after, "What model is this?")
    call = transcript.turns[0].tool_calls[0]
    assert call.error_kind == "none"
    assert call.routed_model_id is None
    assert transcript.turns[0].model_id_mismatch is False


def test_step_limit_reply_marks_the_turn_step_limit() -> None:
    from langfuse_eval.transcript import STEP_LIMIT_REPLY

    after = [
        ai_message("Give me everything about the model."),
        ai_message(STEP_LIMIT_REPLY),
    ]
    transcript = build_transcript_from_state([], after, "Give me everything about the model.")
    turn = transcript.turns[0]
    assert turn.ended == "step_limit"
    assert turn.llm_name == "gpt-oss:120b"


def test_empty_turn_when_no_new_messages() -> None:
    state = [ai_message("Earlier exchange that stays untouched.")]
    transcript = build_transcript_from_state(state, state, "Hello?")
    assert transcript.turns[0].ended == "empty"
    assert transcript.turns[0].tool_calls == []
    assert transcript.turns[0].answer == ""


def test_empty_turn_when_only_the_user_message_is_new() -> None:
    after = [{"type": "human", "content": "Hello, are you there?"}]
    transcript = build_transcript_from_state([], after, "Hello, are you there?")
    assert transcript.turns[0].ended == "empty"
    assert transcript.turns[0].user == "Hello, are you there?"


def test_runner_reported_timeout_overrides_the_ending() -> None:
    after = [ai_message("Hello, are you there?")]
    transcript = build_transcript_from_state([], after, "Hello, are you there?", timed_out=True)
    assert transcript.turns[0].ended == "timeout"


def test_thinking_blocks_are_stripped_from_the_answer() -> None:
    content = [
        {"type": "thinking", "thinking": "I should call get_prediction first."},
        {"type": "text", "text": "The model predicts high risk."},
    ]
    after = [
        ai_message(
            content,
            tool_calls=[
                {
                    "name": "get_prediction",
                    "args": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "id": "call_1",
                }
            ],
        ),
        tool_message("call_1", "get_prediction", prediction_payload("heart-risk")),
        ai_message(content),
    ]
    transcript = build_transcript_from_state([], after, "Predict.")
    assert transcript.turns[0].answer == "The model predicts high risk."


def test_user_texts_sequence_uses_the_current_prompt() -> None:
    transcript = build_transcript_from_state([], [ai_message("Answer.")], ["First", "Second"])
    assert transcript.turns[0].user == "Second"


def test_step_limit_marker_is_pinned_to_the_middleware_constant() -> None:
    """The marker must track the middleware constant in both directions.

    Review focus 4: if the constant's first sentence ever changes, the
    transcript's step-limit detection breaks silently. Loading the middleware
    source read-only via importlib (without executing its imports) keeps the
    package independent of the backend.
    """
    middleware = REPO_ROOT / "backend" / "src" / "agent" / "middleware.py"
    spec = importlib.util.spec_from_file_location("simxai_middleware_source", middleware)
    assert spec is not None and spec.loader is not None
    source = spec.loader.get_data(middleware).decode("utf-8")
    tree = ast.parse(source)
    reply = None
    for node in tree.body:
        targets = getattr(node, "targets", [])
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "STEP_LIMIT_REPLY" for target in targets
        ):
            reply = ast.literal_eval(node.value)
    assert reply is not None, "STEP_LIMIT_REPLY not found in the middleware source"

    # The transcript marker is the constant's first sentence, pinned literally.
    assert STEP_LIMIT_MARKER == "I could not finish that request within the tool-step limit."
    assert is_step_limit_reply(reply)
    drifted = reply.replace("tool-step limit", "step budget")
    assert not is_step_limit_reply(drifted)


# ---------------------------------------------------------------------------
# Adapter B: recorded trace events
# ---------------------------------------------------------------------------


def _events(records: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"schema_version": 2, "sequence": index + 1, "kind": kind, "payload": payload}
        for index, (kind, payload) in enumerate(records)
    ]


def test_validate_agent_step_updates_are_collected_per_turn() -> None:
    update = {"validation_ok": False, "missing_args_info": {"instance": "required"}}
    events = _events(
        [
            ("user_message", {"text": "Predict.", "attachments": []}),
            ("agent_step", {"type": "validate", "data": update}),
            ("assistant_message", {"content": "Please provide the patient values."}),
            ("turn_complete", {"status": "completed"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    assert len(transcript.turns) == 1
    turn = transcript.turns[0]
    assert turn.validate_updates == [update]
    assert turn.tool_calls == []
    assert turn.answer == "Please provide the patient values."
    assert turn.ended == "ok"


def test_unmatched_tool_call_with_json_error_is_a_crash_turn() -> None:
    crash_message = json.dumps({"error": "ValueError", "message": "invalid literal"})
    events = _events(
        [
            ("user_message", {"text": "Explain.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "explain_how_to_still_be_this",
                    "arguments": {"model_id": "heart-risk", "instance": {"age": 58}},
                    "selected_model_id": "heart-risk",
                    "tool_call_id": "call_crash",
                },
            ),
            ("error", {"message": crash_message}),
            ("turn_complete", {"status": "error"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    assert len(transcript.turns) == 1
    turn = transcript.turns[0]
    assert turn.ended == "error"
    assert len(turn.tool_calls) == 1
    call = turn.tool_calls[0]
    assert call.name == "explain_how_to_still_be_this"
    assert call.args == {"model_id": "heart-risk", "instance": {"age": 58}}
    assert call.routed_model_id == "heart-risk"
    assert call.error_kind == "tool_failure"
    assert call.result is None
    assert call.error == {"error": "ValueError", "message": "invalid literal"}


def test_refusal_error_events_group_with_the_unmatched_call() -> None:
    refusal = refusal_payload("get_prediction", missing=["instance"])
    events = _events(
        [
            ("user_message", {"text": "Predict.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_prediction",
                    "arguments": {"model_id": "heart-risk"},
                    "selected_model_id": "heart-risk",
                    "tool_call_id": "call_refused",
                },
            ),
            ("error", {"message": json.dumps(refusal)}),
            ("turn_complete", {"status": "error"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    turn = transcript.turns[0]
    call = turn.tool_calls[0]
    assert call.error_kind == "guard_refusal"
    assert call.result is None
    assert call.error == refusal
    assert turn.validate_updates == [refusal]


def test_tool_result_status_not_executed_marks_guard_refusal() -> None:
    refusal = refusal_payload("get_local_explanation", missing=["instance"])
    events = _events(
        [
            ("user_message", {"text": "Explain.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_local_explanation",
                    "arguments": {"model_id": "heart-risk"},
                    "tool_call_id": "call_refused",
                },
            ),
            (
                "tool_result",
                {
                    "name": "get_local_explanation",
                    "payload": refusal,
                    "tool_call_id": "call_refused",
                },
            ),
            ("assistant_message", {"content": "Please attach an image."}),
            ("turn_complete", {"status": "completed"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    turn = transcript.turns[0]
    call = turn.tool_calls[0]
    assert call.error_kind == "guard_refusal"
    assert call.result is None
    assert turn.answer == "Please attach an image."
    assert turn.ended == "ok"


def test_recorded_tool_results_match_calls_by_id_in_order() -> None:
    events = _events(
        [
            ("user_message", {"text": "Predict then explain.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_prediction",
                    "arguments": {"model_id": "heart-risk"},
                    "tool_call_id": "a",
                },
            ),
            (
                "tool_call",
                {
                    "name": "get_local_explanation",
                    "arguments": {"model_id": "heart-risk"},
                    "tool_call_id": "b",
                },
            ),
            (
                "tool_result",
                {"name": "get_prediction", "payload": {"prediction": "high"}, "tool_call_id": "a"},
            ),
            (
                "tool_result",
                {
                    "name": "get_local_explanation",
                    "payload": {"weights": {"age": 0.5}},
                    "tool_call_id": "b",
                },
            ),
            ("assistant_message", {"content": "High risk; age drives it."}),
            ("turn_complete", {"status": "completed"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    turn = transcript.turns[0]
    assert [call.name for call in turn.tool_calls] == ["get_prediction", "get_local_explanation"]
    assert turn.tool_calls[0].result == {"prediction": "high"}
    assert turn.tool_calls[1].result == {"weights": {"age": 0.5}}
    assert all(call.error_kind == "none" for call in turn.tool_calls)
    assert turn.ended == "ok"


def test_budget_breach_turn_records_the_recorded_error_status() -> None:
    events = _events(
        [
            ("user_message", {"text": "Predict.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_prediction",
                    "arguments": {"model_id": "heart-risk"},
                    "tool_call_id": "a",
                },
            ),
            (
                "tool_result",
                {"name": "get_prediction", "payload": {"prediction": "high"}, "tool_call_id": "a"},
            ),
            ("assistant_message", {"content": "High risk."}),
            ("error", {"message": "max_tool_calls exceeded: observed 2, limit 1"}),
            ("turn_complete", {"status": "error"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    turn = transcript.turns[0]
    assert turn.ended == "error"
    assert turn.tool_calls[0].error_kind == "none"
    assert turn.tool_calls[0].result == {"prediction": "high"}


def test_multi_user_turn_events_split_into_ordered_turns() -> None:
    events = _events(
        [
            ("user_message", {"text": "First", "attachments": []}),
            ("assistant_message", {"content": "One"}),
            ("turn_complete", {"status": "completed"}),
            ("user_message", {"text": "Second", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_prediction",
                    "arguments": {"model_id": "sentiment"},
                    "tool_call_id": "a",
                },
            ),
            (
                "tool_result",
                {"name": "get_prediction", "payload": {"prediction": "pos"}, "tool_call_id": "a"},
            ),
            ("assistant_message", {"content": "Two"}),
            ("turn_complete", {"status": "completed"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    assert [turn.user for turn in transcript.turns] == ["First", "Second"]
    assert [turn.answer for turn in transcript.turns] == ["One", "Two"]
    assert transcript.turns[1].tool_calls[0].routed_model_id == "sentiment"


@pytest.mark.parametrize(
    "model_used",
    [
        {
            "model_id": "sentiment",
            "name": "sentiment",
            "modality": "text",
            "model_type": "classifier",
        },
        {"name": "sentiment", "modality": "text", "model_type": "classifier"},
    ],
)
def test_recorded_model_used_disagreement_flags_the_turn(model_used: dict[str, Any]) -> None:
    payload: dict[str, Any] = {"prediction": "pos", "model_used": model_used}
    events = _events(
        [
            ("user_message", {"text": "Classify.", "attachments": []}),
            (
                "tool_call",
                {
                    "name": "get_prediction",
                    "arguments": {"model_id": "heart-risk"},
                    "tool_call_id": "a",
                },
            ),
            ("tool_result", {"name": "get_prediction", "payload": payload, "tool_call_id": "a"}),
            ("assistant_message", {"content": "Positive."}),
            ("turn_complete", {"status": "completed"}),
        ]
    )
    transcript = build_transcript_from_trace_events(events)
    turn = transcript.turns[0]
    # The recorded routed model stays the LLM's own choice; the flag records it.
    assert turn.tool_calls[0].routed_model_id == "heart-risk"
    assert turn.model_id_mismatch == ("model_id" in model_used)


def _multi_turn_trace_path() -> Path:
    known = REPO_ROOT / "evaluation" / "results" / _KNOWN_MULTI_TURN_TRACE
    if known.is_file():
        return known
    for path in sorted((_results_runs_root()).glob("*/cases/*/*/*/trace.jsonl")):
        with path.open(encoding="utf-8") as handle:
            if sum(1 for line in handle if '"user_message"' in line) >= 2:
                return path
    raise AssertionError("no recorded multi-turn trace under evaluation/results/runs")


def _results_runs_root() -> Path:
    return REPO_ROOT / "evaluation" / "results" / "runs"


def _scenario_path_for(scenario_id: str) -> Path:
    slug, _, number = scenario_id.rpartition("-")
    return REPO_ROOT / "langfuse_eval" / "scenarios" / f"{number}-{slug}.yaml"


def test_real_recorded_multi_turn_trace_replays_to_the_scenario_turns() -> None:
    trace_path = _multi_turn_trace_path()
    events = [json.loads(line) for line in trace_path.open(encoding="utf-8")]
    transcript = build_transcript_from_trace_events(events)

    case_dir = trace_path.parents[1]
    scenario_id = case_dir.name
    scenario_path = _scenario_path_for(scenario_id)
    scenario = yaml.safe_load(scenario_path.read_text(encoding="utf-8"))
    expected_turns = len(scenario["input"]["turns"])

    assert transcript.turns, f"no turns replayed from {trace_path}"
    assert len(transcript.turns) == expected_turns, (
        f"{scenario_id}: transcript has {len(transcript.turns)} turns, "
        f"scenario declares {expected_turns}"
    )
    called = [call for turn in transcript.turns for call in turn.tool_calls]
    assert called, f"{scenario_id}: no tool calls replayed"
    for call in called:
        assert isinstance(call.args, dict)
    with_args = [call for call in called if call.args.get("model_id")]
    assert with_args, f"{scenario_id}: no routed model recorded in any call arguments"
    for call in with_args:
        assert call.routed_model_id == call.args["model_id"]
    answers = [turn.answer for turn in transcript.turns]
    assert any(answer.strip() for answer in answers), f"{scenario_id}: no answer text replayed"
