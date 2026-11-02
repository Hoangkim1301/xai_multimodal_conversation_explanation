import pytest
from langchain_core.messages import AIMessage, HumanMessage

import src.agent.nodes as nodes
from src.agent.nodes import (
    _serialize_message_for_openai,
    call_model,
    clarify_missing_args,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.config.prompts import build_system_prompt
from src.config.runtime_config import LLMConfig
from src.config.settings import settings


class TestValidateToolArgs:
    def test_sets_ok_true_when_valid(self):
        state: AgentState = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc1",
                            "name": "get_prediction",
                            "args": {"instance": {"sepal_length": 5.1}},
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        }
        result = validate_tool_args(state)
        assert result["validation_ok"] is True
        assert result["missing_args_info"] is None

    def test_sets_ok_false_when_missing(self):
        state: AgentState = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc2",
                            "name": "get_local_explanation",
                            "args": {},
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        }
        result = validate_tool_args(state)
        assert result["validation_ok"] is False
        assert result["missing_args_info"] is not None


class TestClarifyMissingArgs:
    def test_returns_ai_message(self, monkeypatch):
        def mock_llm(*args, **kwargs):
            return AIMessage(content="Could you provide the instance values?")

        monkeypatch.setattr("src.agent.nodes._create_llm", mock_llm)
        monkeypatch.setattr(settings, "agent_model", "clarify-model")

        state: AgentState = {
            "messages": [HumanMessage(content="Explain this.")],
            "missing_args_info": [
                {
                    "tool_name": "get_local_explanation",
                    "missing_args": ["instance"],
                    "suggestion": "Please provide the missing parameter(s): instance",
                }
            ],
        }
        result = clarify_missing_args(state)
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)
        assert result["messages"][0].additional_kwargs["metadata"]["llm_name"] == "clarify-model"

    def test_fallback_when_no_missing_info(self):
        state: AgentState = {
            "messages": [],
            "missing_args_info": None,
        }
        result = clarify_missing_args(state)
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)


def test_serialize_openai_message_preserves_multimodal_content():
    message = HumanMessage(
        content=[
            {"type": "text", "text": "Read this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
        ]
    )

    assert _serialize_message_for_openai(message)["content"] == message.content


def test_serialize_openai_message_flattens_assistant_content_blocks():
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Private reasoning"},
            {"type": "text", "text": "Visible answer"},
        ]
    )

    assert _serialize_message_for_openai(message)["content"] == "Visible answer"


def test_system_prompt_separates_image_xai_from_attachment_context():
    prompt = build_system_prompt([])

    assert (
        "only when the user explicitly asks to predict, classify, or explain the attached image"
        in prompt
    )
    assert "Do not select an image XAI model solely because an attachment exists" in prompt
    assert "cannot inspect a supporting attachment" in prompt


def test_system_prompt_requires_weights_in_global_text_explanations():
    prompt = build_system_prompt([])

    assert "Token, Primary class, and Mean absolute weight columns" in prompt
    assert "Always include the numeric mean_abs_weight value" in prompt
    assert "formatted to four decimal places" in prompt


class _FailingThenSuccessfulModel:
    def __init__(self):
        self.inputs = []

    def invoke(self, messages):
        self.inputs.append(messages)
        if len(self.inputs) == 1:
            raise RuntimeError("This model does not support image input")
        return AIMessage(content="I know an image is attached.")


class _SuccessfulModel:
    def invoke(self, messages):
        return AIMessage(content="A response")


def test_call_model_captures_agent_model_for_each_response(monkeypatch):
    model = _SuccessfulModel()
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [])
    monkeypatch.setattr(nodes, "create_llm", lambda: object())
    monkeypatch.setattr(nodes, "bind_tools", lambda llm: model)
    monkeypatch.setattr(nodes, "with_thread_image", lambda messages, config: messages)

    monkeypatch.setattr(settings, "agent_model", "gpt-oss:120b")
    first = call_model(
        {"messages": [HumanMessage(content="First question")]},
        {},
        lambda event: None,
    )["messages"][0]

    monkeypatch.setattr(settings, "agent_model", "qwen3:32b")
    second = call_model(
        {"messages": [HumanMessage(content="Second question")]},
        {},
        lambda event: None,
    )["messages"][0]

    assert first.additional_kwargs["metadata"]["llm_name"] == "gpt-oss:120b"
    assert second.additional_kwargs["metadata"]["llm_name"] == "qwen3:32b"


def test_call_model_retries_without_image_when_multimodal_is_unsupported(monkeypatch):
    model = _FailingThenSuccessfulModel()
    enriched = [HumanMessage(content=[{"type": "image_url"}])]
    fallback = [HumanMessage(content="An image is attached but unavailable.")]
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [])
    monkeypatch.setattr(nodes, "create_llm", lambda: object())
    monkeypatch.setattr(nodes, "bind_tools", lambda llm: model)
    monkeypatch.setattr(nodes, "with_thread_image", lambda messages, config: enriched)
    monkeypatch.setattr(
        nodes,
        "with_attachment_unavailable_notice",
        lambda messages, config: fallback,
    )
    monkeypatch.setattr(settings, "llm_provider", "ollama")

    result = call_model(
        {"messages": [HumanMessage(content="Can you see this?")]},
        {},
        lambda event: None,
    )

    assert model.inputs == [enriched, fallback]
    assert result["messages"][0].content == "I know an image is attached."


def test_call_model_does_not_retry_unrelated_provider_errors(monkeypatch):
    attempts = []

    class FailingModel:
        def invoke(self, messages):
            attempts.append(messages)
            raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [])
    monkeypatch.setattr(nodes, "create_llm", lambda: object())
    monkeypatch.setattr(nodes, "bind_tools", lambda llm: FailingModel())
    monkeypatch.setattr(nodes, "with_thread_image", lambda messages, config: messages)
    monkeypatch.setattr(settings, "llm_provider", "ollama")

    with pytest.raises(RuntimeError, match="401 unauthorized"):
        call_model(
            {"messages": [HumanMessage(content="Hello")]},
            {},
            lambda event: None,
        )

    assert len(attempts) == 1


class _StopAfterClientCreated(Exception):
    pass


def test_openai_compatible_node_client_uses_placeholder_without_key(monkeypatch):
    captured = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            raise _StopAfterClientCreated

    monkeypatch.setattr(nodes, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(
        nodes,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    with pytest.raises(_StopAfterClientCreated):
        nodes._invoke_openai_compatible([])

    assert captured["api_key"] == "not-needed"
    assert captured["base_url"] == "http://gpu-host:8000/v1"
