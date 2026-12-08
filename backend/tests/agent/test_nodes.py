import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from src.agent import llm_factory, middleware, nodes
from src.agent.context import XAIContext
from src.agent.middleware import STEP_LIMIT_REPLY, TurnContext
from src.agent.nodes import build_agent, prepare_turn
from src.agent.tools.registry import TOOLS
from src.config.prompts import resolve_system_prompt
from src.config.settings import settings


class _Recorder:
    """Stands in for the model call: records each request, fails the first `fail_times`."""

    def __init__(self, error_message: str | None = None, fail_times: int = 1):
        self.error_message = error_message
        self.fail_times = fail_times
        self.requests: list[ModelRequest] = []

    def __call__(self, request: ModelRequest):
        self.requests.append(request)
        if self.error_message and len(self.requests) <= self.fail_times:
            raise RuntimeError(self.error_message)
        return AIMessage(content="I know an image is attached.")


def _request(messages, catalog=None, context=None) -> ModelRequest:
    state = {"messages": messages, "model_catalog": catalog or [], "active_image_id": None}
    return ModelRequest(
        model=object(),
        messages=messages,
        system_message=None,
        state=state,
        runtime=Runtime(context=context),
    )


def _patch_model(monkeypatch):
    monkeypatch.setattr(middleware, "create_llm", lambda **kwargs: object())


def test_model_request_gets_the_turn_system_prompt(monkeypatch):
    _patch_model(monkeypatch)
    monkeypatch.setattr(middleware, "build_runtime_model_catalog", lambda _ids=None: [])
    recorder = _Recorder()

    TurnContext().wrap_model_call(_request([HumanMessage(content="Hi")]), recorder)

    assert recorder.requests[0].system_message.content == resolve_system_prompt([])[0]


def test_wrap_model_call_retries_without_image_when_multimodal_is_unsupported(monkeypatch):
    _patch_model(monkeypatch)
    recorder = _Recorder(error_message="This model does not support image input", fail_times=1)
    enriched = [HumanMessage(content=[{"type": "image_url"}])]
    fallback = [HumanMessage(content="An image is attached but unavailable.")]
    monkeypatch.setattr(middleware, "with_thread_image", lambda messages, context: enriched)
    monkeypatch.setattr(
        middleware, "with_attachment_unavailable_notice", lambda messages, context: fallback
    )

    result = TurnContext().wrap_model_call(
        _request([HumanMessage(content="Can you see this?")]), recorder
    )

    assert len(recorder.requests) == 2
    assert recorder.requests[0].messages[-1].content == enriched[0].content
    assert recorder.requests[1].messages[-1].content == fallback[0].content
    assert result.content == "I know an image is attached."


def test_wrap_model_call_does_not_retry_unrelated_provider_errors(monkeypatch):
    _patch_model(monkeypatch)
    recorder = _Recorder(error_message="401 unauthorized", fail_times=99)

    with pytest.raises(RuntimeError, match="401 unauthorized"):
        TurnContext().wrap_model_call(_request([HumanMessage(content="Hello")]), recorder)

    assert len(recorder.requests) == 1


def test_after_model_adds_llm_name_to_the_reply(monkeypatch):
    monkeypatch.setattr(settings, "agent_model", "gpt-oss:120b")
    state = {"messages": [HumanMessage(content="Hi"), AIMessage(content="51", id="ai-1")]}

    update = TurnContext().after_model(state, None)

    reply = update["messages"][0]
    assert reply.id == "ai-1"
    assert reply.additional_kwargs["metadata"]["llm_name"] == "gpt-oss:120b"


def test_before_model_stops_the_turn_at_the_model_call_limit(monkeypatch):
    monkeypatch.setattr(middleware, "MAX_MODEL_CALLS", 2)
    state = {
        "messages": [
            HumanMessage(content="Predict."),
            AIMessage(content="", tool_calls=[{"id": "1", "name": "t", "args": {}}]),
            AIMessage(content="", tool_calls=[{"id": "2", "name": "t", "args": {}}]),
        ]
    }

    update = TurnContext().before_model(state, None)

    assert update["jump_to"] == "end"
    assert update["messages"][0].content == STEP_LIMIT_REPLY


def test_prepare_turn_writes_catalog_and_image_context(monkeypatch):
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda _ids=None: [{"model_id": "m1"}])
    contexts = []

    def active_image(context):
        contexts.append(context)
        return "img-1"

    monkeypatch.setattr(nodes, "get_active_image_instance_id", active_image)
    context = XAIContext(thread_id="thread-1")

    update = prepare_turn({"messages": [HumanMessage(content="Hi")]}, Runtime(context=context))

    assert update == {"model_catalog": [{"model_id": "m1"}], "active_image_id": "img-1"}
    assert contexts == [context]


def test_wrap_model_call_reads_the_thread_from_the_run_context(monkeypatch):
    _patch_model(monkeypatch)
    contexts = []

    def with_image(messages, context):
        contexts.append(context)
        return messages

    monkeypatch.setattr(middleware, "with_thread_image", with_image)
    context = XAIContext(thread_id="thread-1")

    TurnContext().wrap_model_call(
        _request([HumanMessage(content="Hi")], context=context), _Recorder()
    )

    assert contexts == [context]


def test_system_prompt_separates_image_xai_from_attachment_context():
    prompt = resolve_system_prompt([])[0]

    assert "ALWAYS call the relevant image tool" in prompt
    assert "Do not select an image XAI model because an attachment exists" in prompt
    assert "is only conversational context" in prompt
    assert "If you cannot inspect it, say so and ask the user" in prompt
    assert "This works even when you cannot visually inspect the attachment" not in prompt


def test_system_prompt_requires_weights_in_global_text_explanations():
    prompt = resolve_system_prompt([])[0]

    assert "Token, Primary class, and Mean absolute weight columns" in prompt
    assert "Always include the numeric mean_abs_weight value" in prompt
    assert "formatted to four decimal places" in prompt


def _unconfigured_llm(**kwargs):
    raise RuntimeError("LLM endpoint is not configured")


def test_build_agent_does_not_need_an_llm_endpoint(monkeypatch):
    """graph.py calls build_agent() at import; a missing endpoint must not break startup."""
    monkeypatch.setattr(llm_factory, "llm_config", _unconfigured_llm)

    assert build_agent() is not None


def test_built_agent_keeps_the_tools_and_middleware(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _unconfigured_llm)

    agent = build_agent()

    assert set(agent.nodes["tools"].bound.tools_by_name) == {tool.name for tool in TOOLS}
    assert {"model", "tools", "TurnContext.before_model", "ToolSelectedEvents.after_model"} <= set(
        agent.nodes
    )


def test_placeholder_model_is_never_invoked():
    """Every model call is replaced per request; reaching the placeholder is a bug."""
    with pytest.raises(RuntimeError, match="replaced per request"):
        nodes._UnconfiguredModel().invoke([HumanMessage(content="Hi")])
