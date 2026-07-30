import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.nodes import (
    _serialize_message_for_openai,
    call_model,
    clarify_missing_args,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.config.prompts import build_system_prompt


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

    def test_fallback_when_no_missing_info(self):
        state: AgentState = {
            "messages": [],
            "missing_args_info": None,
        }
        result = clarify_missing_args(state)
        assert "messages" in result
        assert isinstance(result["messages"][0], AIMessage)


def test_serialize_openai_message_preserves_multimodal_content():
    message = HumanMessage(content=[
        {"type": "text", "text": "Read this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ])

    assert _serialize_message_for_openai(message)["content"] == message.content


def test_serialize_openai_message_flattens_assistant_content_blocks():
    message = AIMessage(content=[
        {"type": "thinking", "thinking": "Private reasoning"},
        {"type": "text", "text": "Visible answer"},
    ])

    assert _serialize_message_for_openai(message)["content"] == "Visible answer"


def test_system_prompt_separates_image_xai_from_attachment_context():
    prompt = build_system_prompt([])

    assert "only when the user explicitly asks to predict, classify, or explain the attached image" in prompt
    assert "Do not select an image XAI model solely because an attachment exists" in prompt
    assert "cannot inspect a supporting attachment" in prompt
