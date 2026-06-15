import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.nodes import (
    call_model,
    clarify_missing_args,
    generate_conversation_title,
    validate_tool_args,
)
from src.agent.state import AgentState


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


class TestGenerateConversationTitle:

    def test_returns_empty_when_title_exists(self):
        state: AgentState = {
            "messages": [HumanMessage(content="Hello")]
        }
        config = {
            "configurable": {
                "metadata": '{"title": "Existing Title"}'
            }
        }

        class FakeWriter:
            def __call__(self, data):
                pass

        result = generate_conversation_title(state, config, FakeWriter())
        assert result == {}
