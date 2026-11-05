import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

import src.agent.nodes as nodes
from src.agent.nodes import prepare_turn, run_agent
from src.config.prompts import build_system_prompt
from src.config.settings import settings


class _ScriptedModel(BaseChatModel):
    """Records every call; raises the given error for the first ``fail_times`` calls."""

    error_message: str | None = None
    fail_times: int = 1
    inputs: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        self.inputs.append(messages)
        if self.error_message and len(self.inputs) <= self.fail_times:
            raise RuntimeError(self.error_message)
        message = AIMessage(content="I know an image is attached.")
        return ChatResult(generations=[ChatGeneration(message=message)])


def _run(monkeypatch, model: _ScriptedModel, messages, **overrides):
    monkeypatch.setattr(nodes, "create_llm", lambda **kwargs: model)
    state = {"messages": messages, "model_catalog": [], "active_image_id": None, **overrides}
    return run_agent(state, {"configurable": {}})


def test_run_agent_captures_agent_model_for_each_response(monkeypatch):
    model = _ScriptedModel()
    monkeypatch.setattr(settings, "agent_model", "gpt-oss:120b")
    first = _run(monkeypatch, model, [HumanMessage(content="First question")])["messages"][0]

    monkeypatch.setattr(settings, "agent_model", "qwen3:32b")
    second = _run(monkeypatch, _ScriptedModel(), [HumanMessage(content="Second question")])
    second = second["messages"][0]

    assert first.additional_kwargs["metadata"]["llm_name"] == "gpt-oss:120b"
    assert second.additional_kwargs["metadata"]["llm_name"] == "qwen3:32b"


def test_run_agent_returns_only_new_messages(monkeypatch):
    model = _ScriptedModel()
    history = [HumanMessage(content="Hello")]

    result = _run(monkeypatch, model, history)

    assert [type(m) for m in result["messages"]] == [AIMessage]
    assert result["messages"][0].content == "I know an image is attached."


def test_run_agent_retries_without_image_when_multimodal_is_unsupported(monkeypatch):
    model = _ScriptedModel(error_message="This model does not support image input", fail_times=1)
    enriched = [HumanMessage(content=[{"type": "image_url"}])]
    fallback = [HumanMessage(content="An image is attached but unavailable.")]
    monkeypatch.setattr(nodes, "with_thread_image", lambda messages, config: enriched)
    monkeypatch.setattr(
        nodes,
        "with_attachment_unavailable_notice",
        lambda messages, config: fallback,
    )

    result = _run(monkeypatch, model, [HumanMessage(content="Can you see this?")])

    assert len(model.inputs) == 2
    assert model.inputs[0][-1].content == enriched[0].content
    assert model.inputs[1][-1].content == fallback[0].content
    assert result["messages"][-1].content == "I know an image is attached."


def test_run_agent_does_not_retry_unrelated_provider_errors(monkeypatch):
    model = _ScriptedModel(error_message="401 unauthorized", fail_times=99)

    with pytest.raises(RuntimeError, match="401 unauthorized"):
        _run(monkeypatch, model, [HumanMessage(content="Hello")])

    assert len(model.inputs) == 1


def test_prepare_turn_writes_catalog_and_image_context(monkeypatch):
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [{"model_id": "m1"}])
    monkeypatch.setattr(nodes, "get_active_image_instance_id", lambda config: "img-1")

    update = prepare_turn({"messages": [HumanMessage(content="Hi")]}, {"configurable": {}})

    assert update == {"model_catalog": [{"model_id": "m1"}], "active_image_id": "img-1"}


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
