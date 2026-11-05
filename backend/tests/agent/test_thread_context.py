import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from src.agent import middleware, thread_context
from src.agent.middleware import XAIToolGuard
from src.agent.state import AgentState
from src.models.instance_store import InstanceRecord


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


def test_no_thread_attachment_refuses_even_if_tool_call_has_an_id(monkeypatch):
    monkeypatch.setattr(
        middleware,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": "image-model"},
    )
    monkeypatch.setattr(middleware, "active_model_is_image", lambda model_id=None: True)
    state = _image_tool_state({"instance_id": "untrusted-client-id"})
    call = state["messages"][-1].tool_calls[0]
    request = ToolCallRequest(tool_call=call, tool=None, state=state, runtime=None)
    handler_calls = []

    result = XAIToolGuard(active_image_id=None).wrap_tool_call(
        request, lambda req: handler_calls.append(req)
    )

    assert handler_calls == []
    payload = json.loads(result.content)
    assert payload["status"] == "not_executed"
    assert payload["missing_args"] == ["chat_image"]
    assert "attach an image" in payload["instruction"].lower()


def test_non_image_models_leave_tool_calls_unchanged(monkeypatch):
    state = _image_tool_state({"sepal_length": 5.1})
    monkeypatch.setattr(thread_context, "active_model_is_image", lambda: False)

    assert thread_context.inject_active_image_instance(state, {}) is state


class _ImagePath:
    def read_bytes(self):
        return b"image-bytes"


def test_thread_image_is_appended_without_a_capability_flag(monkeypatch):
    record = InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=_ImagePath(),
        original_name="chart.png",
        mime_type="image/png",
        thread_id="thread-id",
    )
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda config: "image-1",
    )
    monkeypatch.setattr(thread_context.instance_store, "get", lambda instance_id: record)
    messages = [
        SystemMessage(content="rules"),
        HumanMessage(content="What does this chart show?"),
    ]

    result = thread_context.with_thread_image(messages, {})

    assert result[0] is messages[0]
    assert result[-1].content[0] == {
        "type": "text",
        "text": "What does this chart show?",
    }
    assert result[-1].content[1]["type"] == "image_url"
    assert result[-1].content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_thread_image_helper_leaves_messages_unchanged_without_attachment(monkeypatch):
    messages = [HumanMessage(content="Read the screenshot")]
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda config: None,
    )

    assert thread_context.with_thread_image(messages, {}) is messages


def test_attachment_unavailable_notice_preserves_user_text(monkeypatch):
    messages = [HumanMessage(content="Can you see this number?")]
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda config: "image-1",
    )

    result = thread_context.with_attachment_unavailable_notice(messages, {})

    assert "Can you see this number?" in result[-1].content
    assert "An image is attached to this chat" in result[-1].content
    assert "Do not claim that no image was uploaded" in result[-1].content


@pytest.mark.parametrize(
    "message",
    [
        "This model does not support image input",
        "This model does not support images",
        "Multimodal input is not supported by the selected model",
    ],
)
def test_explicit_unsupported_multimodal_errors_are_retryable(message):
    assert thread_context.is_unsupported_multimodal_error(RuntimeError(message))


@pytest.mark.parametrize(
    "message",
    [
        "401 unauthorized",
        "connection refused",
        "invalid image format",
    ],
)
def test_unrelated_provider_errors_are_not_retryable(message):
    assert not thread_context.is_unsupported_multimodal_error(RuntimeError(message))
