from types import SimpleNamespace

from simxai_eval.events import (
    ObservedToolCall,
    ObservedToolResult,
    ObservedTrace,
    build_canonical_trace,
    extract_trace,
    load_observed_trace,
    normalize_chunk,
)


def test_normalizes_validate_update_with_selected_model() -> None:
    chunk = SimpleNamespace(
        event="updates",
        data={
            "validate": {
                "routing_ok": True,
                "validation_ok": True,
                "selected_model_id": "heart",
            }
        },
    )

    event = normalize_chunk(4, chunk, 120.0)

    assert event.sequence == 4
    assert event.event_type == "updates"
    assert event.elapsed_ms == 120.0
    assert event.data["validate"]["selected_model_id"] == "heart"


def test_normalizes_custom_namespace_without_dropping_step_data() -> None:
    chunk = SimpleNamespace(
        event="custom",
        data={"ns": "step", "data": {"step": "running_tool", "tool": "get_prediction"}},
        namespace=("tools:abc",),
    )

    event = normalize_chunk(2, chunk, 5.5)

    assert event.namespace == ["tools:abc"]
    assert event.data == {
        "ns": "step",
        "data": {"step": "running_tool", "tool": "get_prediction"},
    }


def test_extracts_tool_call_and_tool_result_from_state_messages() -> None:
    state = {
        "values": {
            "messages": [
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "name": "get_prediction",
                            "args": {"age": 67, "model_id": "heart"},
                        }
                    ],
                },
                {
                    "type": "tool",
                    "name": "get_prediction",
                    "tool_call_id": "call-1",
                    "content": '{"predicted_label":"high"}',
                },
                {
                    "type": "ai",
                    "content": "The prediction is high.",
                    "tool_calls": [],
                },
            ]
        }
    }

    trace = extract_trace([], state)

    assert trace.tool_calls[0].name == "get_prediction"
    assert trace.tool_calls[0].selected_model_id == "heart"
    assert trace.tool_results[0].payload["predicted_label"] == "high"
    assert trace.final_answer == "The prediction is high."


def test_extract_trace_can_project_only_new_messages_from_cumulative_state() -> None:
    previous_state = {
        "values": {
            "messages": [
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [
                        {"id": "call-1", "name": "get_prediction", "args": {}}
                    ],
                }
            ]
        }
    }
    current_state = {
        "values": {
            "messages": [
                *previous_state["values"]["messages"],
                {
                    "type": "tool",
                    "name": "get_prediction",
                    "tool_call_id": "call-1",
                    "content": "{\"predicted_label\":\"high\"}",
                },
                {
                    "type": "ai",
                    "content": "The prediction is high.",
                    "tool_calls": [],
                },
            ]
        }
    }

    trace = extract_trace([], current_state, previous_state=previous_state)

    assert trace.tool_calls == []
    assert trace.tool_results[0].payload["predicted_label"] == "high"
    assert trace.final_answer == "The prediction is high."


def test_extracts_validation_and_custom_step_evidence() -> None:
    events = [
        normalize_chunk(
            1,
            SimpleNamespace(
                event="updates",
                data={
                    "validate": {
                        "validation_ok": False,
                        "missing_args_info": {"age": "missing"},
                    }
                },
            ),
            10,
        ),
        normalize_chunk(
            2,
            SimpleNamespace(
                event="custom",
                data={"ns": "step", "data": {"step": "tool_selected"}},
            ),
            20,
        ),
    ]

    trace = extract_trace(events, {"values": {"messages": []}})

    assert trace.validate_updates == [
        {"validation_ok": False, "missing_args_info": {"age": "missing"}}
    ]
    assert trace.custom_steps == [{"step": "tool_selected"}]


def test_non_json_tool_output_is_preserved_as_raw_text() -> None:
    state = {
        "values": {
            "messages": [
                {
                    "type": "tool",
                    "name": "get_prediction",
                    "content": "provider unavailable",
                }
            ]
        }
    }

    trace = extract_trace([], state)

    assert trace.tool_results[0].payload == {"raw": "provider unavailable"}
    assert trace.errors == []


def test_canonical_trace_preserves_observable_conversation_without_catalog() -> None:
    observed = ObservedTrace(
        tool_calls=[ObservedToolCall(name="get_prediction", arguments={"age": 52})],
        tool_results=[ObservedToolResult(name="get_prediction", payload={"label": "low"})],
        custom_steps=[{"step": "analyzing"}],
        final_answer="The prediction is low.",
    )
    trace = build_canonical_trace(
        [{"text": "Predict age 52", "attachments": []}], observed, []
    )

    assert [event.kind for event in trace] == [
        "user_message", "agent_step", "tool_call", "tool_result",
        "assistant_message", "turn_complete",
    ]
    assert "model_catalog" not in str([event.payload for event in trace])
    assert load_observed_trace(trace).tool_results == observed.tool_results


def test_canonical_trace_interleaves_multi_turn_observations() -> None:
    observations = [
        ObservedTrace(custom_steps=[{"step": "first"}], final_answer="First answer"),
        ObservedTrace(custom_steps=[{"step": "second"}], final_answer="Second answer"),
    ]

    trace = build_canonical_trace(
        [
            {"text": "First question", "attachments": []},
            {"text": "Second question", "attachments": []},
        ],
        observations,
        [10, 20],
    )

    assert [event.kind for event in trace] == [
        "user_message",
        "agent_step",
        "assistant_message",
        "turn_complete",
        "user_message",
        "agent_step",
        "assistant_message",
        "turn_complete",
    ]
    assert [event.elapsed_ms for event in trace if event.kind == "turn_complete"] == [
        10,
        20,
    ]
