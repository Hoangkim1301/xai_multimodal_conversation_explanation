"""Hardening middleware (docs/adr/0013): what each setting adds, and that the retries act.

No network: the models are fakes, and ``create_llm`` is patched so no client is built.
"""

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from src.agent import nodes
from src.config.runtime_config import HardeningConfig

HARDENING_TYPES = (
    SummarizationMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    ToolRetryMiddleware,
    ToolCallLimitMiddleware,
)

OFF = HardeningConfig(
    model_retries=0,
    tool_retries=0,
    tool_call_limit=0,
    summarize=False,
    summarize_tokens=60000,
    summarize_keep=20,
    fallback_model="",
)
DEFAULT = HardeningConfig(
    **{**OFF.__dict__, "model_retries": 2, "tool_retries": 2, "tool_call_limit": 25}
)


class _Chat(BaseChatModel):
    """A model that answers "ok". Stands in for every create_llm() client."""

    @property
    def _llm_type(self) -> str:
        return "chat-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


class _FlakyModel(BaseChatModel):
    """Raises ConnectionError for the first `failures` calls, then answers `reply`."""

    failures: int = 1
    reply: str = "recovered"
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "flaky-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("upstream reset")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


class _ScriptedChat(BaseChatModel):
    """Returns `script` in order; the last message repeats."""

    script: list
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(autouse=True)
def _fake_llm_clients(monkeypatch):
    monkeypatch.setattr(nodes, "create_llm", lambda **kwargs: _Chat())


def _types(middleware: list) -> list[type]:
    return [type(item) for item in middleware]


def test_all_off_adds_no_hardening_middleware():
    assert nodes._hardening_middleware(OFF, ["get_prediction", "bash"]) == ([], [])


def test_defaults_add_model_retry_tool_retry_and_tool_call_limit():
    model_side, tool_side = nodes._hardening_middleware(DEFAULT, ["get_prediction"])

    assert _types(model_side) == [ModelRetryMiddleware]
    assert _types(tool_side) == [ToolRetryMiddleware, ToolCallLimitMiddleware]
    assert tool_side[1].run_limit == 25


def test_summarize_and_fallback_are_added_only_when_set():
    config = HardeningConfig(**{**DEFAULT.__dict__, "summarize": True, "fallback_model": "fb"})

    model_side, _ = nodes._hardening_middleware(config, [])

    assert _types(model_side) == [
        SummarizationMiddleware,
        ModelFallbackMiddleware,
        ModelRetryMiddleware,
    ]


def test_tool_retry_skips_bash_and_task():
    _, tool_side = nodes._hardening_middleware(DEFAULT, ["get_prediction", "bash", "task"])
    retry = tool_side[0]

    assert retry._should_retry_tool("get_prediction")
    assert not retry._should_retry_tool("bash")
    assert not retry._should_retry_tool("task")


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (OFF, []),
        (DEFAULT, [ModelRetryMiddleware, ToolRetryMiddleware, ToolCallLimitMiddleware]),
        (
            HardeningConfig(**{**DEFAULT.__dict__, "summarize": True, "fallback_model": "fb"}),
            [
                SummarizationMiddleware,
                ModelFallbackMiddleware,
                ModelRetryMiddleware,
                ToolRetryMiddleware,
                ToolCallLimitMiddleware,
            ],
        ),
    ],
)
def test_build_agent_lists_hardening_per_setting(monkeypatch, config, expected):
    monkeypatch.setattr(nodes, "hardening_config", lambda: config)
    captured = {}
    real = nodes.create_agent
    monkeypatch.setattr(nodes, "create_agent", lambda **kw: captured.update(kw) or real(**kw))

    nodes.build_agent()

    found = [m for m in captured["middleware"] if isinstance(m, HARDENING_TYPES)]
    assert _types(found) == expected


def test_build_agent_with_everything_off_has_no_hardening_middleware(monkeypatch):
    monkeypatch.setattr(nodes, "hardening_config", lambda: OFF)
    captured = {}
    real = nodes.create_agent
    monkeypatch.setattr(nodes, "create_agent", lambda **kw: captured.update(kw) or real(**kw))

    nodes.build_agent()

    assert not [m for m in captured["middleware"] if isinstance(m, HARDENING_TYPES)]


def test_flaky_model_call_is_retried():
    model = _FlakyModel(failures=1)
    model_side, _ = nodes._hardening_middleware(DEFAULT, [])
    agent = create_agent(model=model, tools=[], middleware=model_side)

    result = agent.invoke({"messages": [HumanMessage(content="hi")]})

    assert model.calls == 2
    assert result["messages"][-1].content == "recovered"


def test_model_retry_reraises_after_its_retries_are_used_up():
    model = _FlakyModel(failures=99)
    model_side, _ = nodes._hardening_middleware(DEFAULT, [])
    agent = create_agent(model=model, tools=[], middleware=model_side)

    with pytest.raises(ConnectionError):
        agent.invoke({"messages": [HumanMessage(content="hi")]})
    assert model.calls == 3  # the first call and two retries


def test_fallback_model_answers_when_the_primary_keeps_failing(monkeypatch):
    fallback = _FlakyModel(failures=0, reply="from fallback")
    monkeypatch.setattr(
        nodes, "create_llm", lambda **kwargs: fallback if kwargs.get("model") == "fb" else _Chat()
    )
    config = HardeningConfig(**{**OFF.__dict__, "fallback_model": "fb"})
    model_side, _ = nodes._hardening_middleware(config, [])
    primary = _FlakyModel(failures=99)
    agent = create_agent(model=primary, tools=[], middleware=model_side)

    result = agent.invoke({"messages": [HumanMessage(content="hi")]})

    assert result["messages"][-1].content == "from fallback"
    assert fallback.calls == 1


def test_flaky_tool_call_is_retried():
    attempts = {"n": 0}

    @tool
    def flaky_lookup(text: str) -> str:
        """Look up a value; fails on the first attempt."""
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("slow backend")
        return "found"

    _, tool_side = nodes._hardening_middleware(DEFAULT, ["flaky_lookup"])
    model = _ScriptedChat(
        script=[
            AIMessage(
                content="",
                tool_calls=[{"name": "flaky_lookup", "args": {"text": "x"}, "id": "c1"}],
            ),
            AIMessage(content="done"),
        ]
    )
    agent = create_agent(model=model, tools=[flaky_lookup], middleware=tool_side)

    result = agent.invoke({"messages": [HumanMessage(content="look it up")]})

    assert attempts["n"] == 2
    tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert tool_results[-1].content == "found"
