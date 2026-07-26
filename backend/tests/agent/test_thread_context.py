from langchain_core.messages import AIMessage

from src.agent import thread_context
from src.agent.nodes import clarify_missing_args, validate_tool_args
from src.agent.state import AgentState


def _image_tool_state(instance: dict) -> AgentState:
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tool-call",
                        "name": "get_local_explanation",
                        "args": {"instance": instance},
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


def test_injected_thread_image_overrides_a_stale_tool_argument(monkeypatch):
    state = _image_tool_state({"instance_id": "stale-client-id"})
    monkeypatch.setattr(thread_context, "active_model_is_image", lambda: True)
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda config: "server-owned-image-id",
    )

    result = thread_context.inject_active_image_instance(
        state,
        {"configurable": {"xai_thread_id": "thread-id"}},
    )

    assert result["messages"][-1].tool_calls[0]["args"] == {
        "instance": {"instance_id": "server-owned-image-id"}
    }
    assert state["messages"][-1].tool_calls[0]["args"] == {
        "instance": {"instance_id": "stale-client-id"}
    }


def test_no_thread_attachment_clarifies_even_if_tool_call_has_an_id(monkeypatch):
    import src.agent.nodes as nodes

    monkeypatch.setattr(nodes, "active_model_is_image", lambda: True)
    monkeypatch.setattr(nodes, "get_active_image_instance_id", lambda config: None)
    result = validate_tool_args(
        _image_tool_state({"instance_id": "untrusted-client-id"}),
        {"configurable": {"xai_thread_id": "thread-id"}},
    )

    assert result["validation_ok"] is False
    assert result["missing_args_info"][0]["missing_attachment"] is True
    clarification = clarify_missing_args({"messages": [], **result})
    assert "Attach an image" in clarification["messages"][0].content


def test_non_image_models_leave_tool_calls_unchanged(monkeypatch):
    state = _image_tool_state({"sepal_length": 5.1})
    monkeypatch.setattr(thread_context, "active_model_is_image", lambda: False)

    assert thread_context.inject_active_image_instance(state, {}) is state
