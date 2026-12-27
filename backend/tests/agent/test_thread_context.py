import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from src.agent import middleware, thread_context
from src.agent.context import XAIContext
from src.agent.middleware import XAIToolGuard
from src.agent.state import AgentState
from src.config.settings import settings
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

    result = XAIToolGuard().wrap_tool_call(request, lambda req: handler_calls.append(req))

    assert handler_calls == []
    payload = json.loads(result.content)
    assert payload["status"] == "not_executed"
    assert payload["missing_args"] == ["chat_image"]
    assert "attach an image" in payload["instruction"].lower()


class _ImagePath:
    def read_bytes(self):
        return b"image-bytes"


def _chart_record(path) -> InstanceRecord:
    return InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=path,
        original_name="chart.png",
        mime_type="image/png",
        thread_id="thread-id",
    )


def test_thread_image_is_appended_without_a_capability_flag(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"image-bytes")
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda context: "image-1",
    )
    monkeypatch.setattr(
        thread_context.instance_store,
        "get",
        lambda instance_id: _chart_record(image_path),
    )
    messages = [
        SystemMessage(content="rules"),
        HumanMessage(content="What does this chart show?"),
    ]

    result = thread_context.with_thread_image(messages, XAIContext())

    assert result[0] is messages[0]
    assert result[-1].content[0] == {
        "type": "text",
        "text": "What does this chart show?",
    }
    assert result[-1].content[1]["type"] == "image_url"
    assert result[-1].content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_thread_image_is_attached_even_when_the_agent_model_name_looks_text_only(
    monkeypatch, tmp_path
):
    # No model-name allowlist: a text-only provider is handled by the provider-rejection retry.
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"image-bytes")
    monkeypatch.setattr(
        "src.config.runtime_config.llm_config",
        lambda: SimpleNamespace(agent_model="gpt-oss:120b"),
    )
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda context: "image-1",
    )
    monkeypatch.setattr(
        thread_context.instance_store,
        "get",
        lambda instance_id: _chart_record(image_path),
    )
    messages = [HumanMessage(content="What does this chart show?")]

    result = thread_context.with_thread_image(messages, XAIContext())

    assert isinstance(result[-1].content, list)
    assert result[-1].content[1]["type"] == "image_url"
    assert "could not inspect it" not in str(result[-1].content)


def _stage_image(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"image-bytes")
    monkeypatch.setattr(thread_context, "get_active_image_instance_id", lambda context: "image-1")
    monkeypatch.setattr(
        thread_context.instance_store, "get", lambda instance_id: _chart_record(image_path)
    )


@pytest.mark.parametrize("llm_vision", [None, True])
def test_image_is_attached_unless_llm_vision_is_false(monkeypatch, tmp_path, llm_vision):
    _stage_image(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "llm_vision", llm_vision)

    result = thread_context.with_thread_image([HumanMessage(content="Look")], XAIContext())

    assert result[-1].content[1]["type"] == "image_url"


def test_llm_vision_false_sends_only_a_text_note(monkeypatch, tmp_path):
    _stage_image(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "llm_vision", False)

    result = thread_context.with_thread_image([HumanMessage(content="Look")], XAIContext())

    assert isinstance(result[-1].content, str)
    assert "could not inspect it" in result[-1].content


def test_thread_image_helper_leaves_messages_unchanged_without_attachment(monkeypatch):
    messages = [HumanMessage(content="Read the screenshot")]
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda context: None,
    )

    assert thread_context.with_thread_image(messages, XAIContext()) is messages


def test_attachment_unavailable_notice_preserves_user_text(monkeypatch):
    messages = [HumanMessage(content="Can you see this number?")]
    monkeypatch.setattr(
        thread_context,
        "get_active_image_instance_id",
        lambda context: "image-1",
    )

    result = thread_context.with_attachment_unavailable_notice(messages, XAIContext())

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
        "This model's maximum context length is 8192 tokens. Your messages used 9000 tokens.",
        "Input exceeds model's maximum context length",
        "maximum context length exceeded",
    ],
)
def test_context_overflow_errors_are_not_treated_as_multimodal_unsupported(message):
    assert not thread_context.is_unsupported_multimodal_error(RuntimeError(message))
    assert thread_context.is_unsupported_multimodal_error(
        RuntimeError("This model does not support image input")
    )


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


def test_thread_id_comes_from_the_run_context():
    assert thread_context.get_thread_id(XAIContext(thread_id="thread-1")) == "thread-1"


@pytest.mark.parametrize("context", [None, XAIContext(), XAIContext(thread_id=None)])
def test_thread_id_is_none_without_a_context_value(context):
    assert thread_context.get_thread_id(context) is None


def test_thread_id_ignores_the_old_configurable_key():
    assert thread_context.get_thread_id({"configurable": {"xai_thread_id": "thread-1"}}) is None


def test_active_image_is_resolved_for_the_context_thread(monkeypatch):
    lookups = []
    record = InstanceRecord(
        instance_id="image-1",
        instance_type="image",
        path=_ImagePath(),
        original_name="chart.png",
        mime_type="image/png",
        thread_id="thread-1",
    )

    def get_for_thread(thread_id):
        lookups.append(thread_id)
        return record

    monkeypatch.setattr(thread_context.instance_store, "get_for_thread", get_for_thread)

    assert thread_context.get_active_image_instance_id(XAIContext(thread_id="thread-1")) == (
        "image-1"
    )
    assert thread_context.get_active_image_instance_id(None) is None
    assert lookups == ["thread-1"]


def test_without_image_payloads_strips_ui_human_image_urls_and_keeps_data_uris():
    from src.agent.message_utils import without_image_payloads

    ui_msg = HumanMessage(
        content=[
            {"type": "text", "text": "What is in this photo?"},
            {
                "type": "image_url",
                "image_url": {"url": "/api/threads/t1/instances/i1/content"},
            },
        ]
    )
    runtime_vlm_msg = HumanMessage(
        content=[
            {"type": "text", "text": "Explain this prediction"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]
    )

    cleaned = without_image_payloads([ui_msg, runtime_vlm_msg])

    assert cleaned[0].content == "What is in this photo?"
    assert isinstance(cleaned[1].content, list)
    assert cleaned[1].content[1]["image_url"]["url"] == "data:image/png;base64,QUJD"


def _heatmap_history(final_question: str) -> list:
    from langchain_core.messages import ToolMessage

    return [
        HumanMessage(content="Explain this image"),
        ToolMessage(
            content=json.dumps({"overlay_b64": "A" * 100, "method": "gefa"}),
            name="get_local_explanation",
            tool_call_id="call-1",
        ),
        AIMessage(content="The heatmap is in the app."),
        HumanMessage(content=final_question),
    ]


def test_heatmap_is_reused_only_for_questions_about_the_heatmap():
    messages = _heatmap_history("Which part does the heatmap highlight?")
    found = thread_context._extract_gefa_overlay_from_messages(messages, 3, messages[3].content)

    assert found is not None
    assert found[0] == "A" * 100


@pytest.mark.parametrize(
    "question",
    [
        "Give me an explanation of the model",
        "What is the red flag in this data?",
        "Which region of the world is this from?",
        "Focus on the main idea",
    ],
)
def test_generic_follow_ups_do_not_reuse_an_old_heatmap(question):
    messages = _heatmap_history(question)

    assert thread_context._extract_gefa_overlay_from_messages(messages, 3, question) is None
