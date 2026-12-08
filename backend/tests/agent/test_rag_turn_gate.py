"""Per-call plugin gate in TurnContext: no documents means the prompt and tools match RAG off."""

import dataclasses
import json

import pytest
from langchain.agents.middleware import ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.runtime import Runtime

from src.agent import middleware
from src.agent.middleware import TurnContext
from src.agent.tools.registry import TOOLS
from src.rag.plugin import PLUGIN, search_documents


class _Recorder:
    def __init__(self) -> None:
        self.requests: list[ModelRequest] = []

    def __call__(self, request: ModelRequest):
        self.requests.append(request)
        return AIMessage(content="ok")


@pytest.fixture(autouse=True)
def no_real_model(monkeypatch):
    monkeypatch.setattr(middleware, "create_llm", lambda *args, **kwargs: object())
    monkeypatch.setattr(middleware, "build_runtime_model_catalog", lambda _ids=None: [])


def _run(turn: TurnContext, messages, tools) -> ModelRequest:
    state = {"messages": messages, "model_catalog": [], "active_image_id": None}
    request = ModelRequest(
        model=object(),
        messages=messages,
        system_message=None,
        tools=tools,
        state=state,
        runtime=Runtime(context=None),
    )
    recorder = _Recorder()
    turn.wrap_model_call(request, recorder)
    return recorder.requests[0]


def _plugin(active: bool):
    return dataclasses.replace(PLUGIN, active=lambda: active)


def _tool_schemas(tools) -> str:
    return json.dumps([convert_to_openai_tool(tool) for tool in tools], sort_keys=True)


def test_without_indexed_documents_prompt_and_tools_match_rag_off():
    messages = [HumanMessage(content="What does the paper say?")]
    rag_off = _run(TurnContext(), messages, TOOLS)

    gated = _run(
        TurnContext(plugins=[_plugin(active=False)]),
        messages,
        [*TOOLS, search_documents],
    )

    assert gated.system_message.content.encode() == rag_off.system_message.content.encode()
    assert _tool_schemas(gated.tools) == _tool_schemas(rag_off.tools)
    assert "search_documents" not in [tool.name for tool in gated.tools]


def test_with_indexed_documents_the_skill_and_the_search_tool_are_offered():
    messages = [HumanMessage(content="What does the paper say?")]

    request = _run(
        TurnContext(plugins=[_plugin(active=True)]),
        messages,
        [*TOOLS, search_documents],
    )

    assert PLUGIN.skill in request.system_message.content
    assert "search_documents" in [tool.name for tool in request.tools]


def test_the_prompt_without_documents_is_byte_identical_to_no_plugins():
    base = _run(TurnContext(), [HumanMessage(content="hi")], TOOLS)
    inactive = _run(TurnContext(plugins=[_plugin(False)]), [HumanMessage(content="hi")], TOOLS)

    assert inactive.system_message.content == base.system_message.content
    assert PLUGIN.skill not in inactive.system_message.content


def test_a_stale_search_result_is_stubbed_in_the_model_view_only(monkeypatch):
    def search(call_id, query, text):
        call = {"id": call_id, "name": "search_documents", "args": {"query": query}}
        artifact = {"query": query, "mode": "hybrid", "passages": [{"number": 1, "source": "a.md"}]}
        return [
            AIMessage(content="", tool_calls=[call]),
            ToolMessage(
                content=text, tool_call_id=call_id, name="search_documents", artifact=artifact
            ),
        ]

    messages = [
        HumanMessage(content="first"),
        *search("c1", "old question", "OLD FULL PASSAGE TEXT"),
        HumanMessage(content="second"),
        *search("c2", "new question", "NEW FULL PASSAGE TEXT"),
    ]
    original = [m.model_copy() for m in messages]

    request = _run(TurnContext(plugins=[_plugin(True)]), messages, [*TOOLS, search_documents])

    seen = [m.content for m in request.messages if isinstance(m, ToolMessage)]
    assert seen == [
        '[earlier document search for "old question": passages [1] a.md]',
        "NEW FULL PASSAGE TEXT",
    ]
    assert [m.content for m in messages] == [m.content for m in original]
