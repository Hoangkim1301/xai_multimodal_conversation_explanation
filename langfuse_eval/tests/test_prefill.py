"""Prefill helpers: building from a real transcript, placeholders, message conversion."""

from __future__ import annotations

import json

from langfuse_eval.prefill import (
    prefill_from_transcript,
    prefill_to_messages,
    resolve_model_placeholders,
)

UUID = "07c94cfc-6c98-4777-aaa6-8975fae175b0"
RESULT = {"predicted_label": "high", "model_id": UUID, "model_used": {"model_id": UUID}}
TURN = {
    "user": "Predict.",
    "tool_calls": [
        {
            "name": "get_prediction",
            "args": {"instance": {"age": 58}, "model_id": UUID},
            "result": RESULT,
        }
    ],
    "answer": "High risk.",
}


def test_prefill_is_built_from_a_real_turn_with_the_tool_result_unchanged() -> None:
    prefill = prefill_from_transcript([TURN])
    assert [m["role"] for m in prefill] == ["user", "agent", "tool", "agent"]
    assert prefill[1]["tool_calls"][0]["arguments"]["instance"] == {"age": 58}
    assert prefill[2]["result"]["predicted_label"] == "high"
    assert prefill[3]["text"] == "High risk."


def test_model_ids_become_portable_placeholders_and_resolve_back() -> None:
    prefill = prefill_from_transcript([TURN], {"heart-risk": UUID})
    assert UUID not in json.dumps(prefill)
    assert prefill[2]["result"]["model_id"] == "{model:heart-risk}"
    restored = resolve_model_placeholders(prefill, {"heart-risk": "NEW-ID"})
    assert restored[2]["result"]["model_used"]["model_id"] == "NEW-ID"
    assert restored[1]["tool_calls"][0]["arguments"]["model_id"] == "NEW-ID"


def test_unknown_alias_is_left_visible() -> None:
    assert resolve_model_placeholders("{model:typo}", {"heart-risk": "X"}) == "{model:typo}"


def test_refused_calls_without_a_result_are_left_out() -> None:
    turn = {"user": "q", "tool_calls": [{"name": "t", "args": {}, "result": None}], "answer": "a"}
    assert [m["role"] for m in prefill_from_transcript([turn])] == ["user", "agent"]


def test_tool_messages_are_matched_to_calls_in_order() -> None:
    prefill = [
        {
            "role": "agent",
            "tool_calls": [{"name": "a", "arguments": {}}, {"name": "a", "arguments": {}}],
        },
        {"role": "tool", "name": "a", "result": 1},
        {"role": "tool", "name": "a", "result": 2},
    ]
    messages = prefill_to_messages(prefill)
    assert [m["tool_call_id"] for m in messages[1:]] == ["prefill_call_1", "prefill_call_2"]


def test_seeded_agent_messages_carry_the_real_agent_name() -> None:
    messages = prefill_to_messages(
        [{"role": "user", "text": "q"}, {"role": "agent", "text": "a"}]
    )
    assert messages[1]["name"] == "simxai_agent"
