from types import SimpleNamespace

from simxai_eval.events import extract_trace, normalize_chunk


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
