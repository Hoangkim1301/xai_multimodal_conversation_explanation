"""search_documents is scoped by the turn's selected model, injected by XAIToolGuard."""

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from src.agent import middleware as mw
from src.agent.middleware import XAIToolGuard


def _call(args: dict) -> dict:
    return {"id": "c1", "name": "search_documents", "args": args, "type": "tool_call"}


def _run(call: dict) -> list[dict]:
    seen: list[dict] = []

    def handler(request: ToolCallRequest) -> ToolMessage:
        seen.append(request.tool_call)
        return ToolMessage(content=json.dumps({"ok": True}), tool_call_id="c1", name="x")

    messages = [
        HumanMessage(content="What does the paper say?"),
        AIMessage(content="", tool_calls=[call]),
    ]
    request = ToolCallRequest(tool_call=call, tool=None, state={"messages": messages}, runtime=None)
    XAIToolGuard().wrap_tool_call(request, handler)
    return seen


def test_the_selected_model_is_passed_as_the_search_scope(monkeypatch):
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": "model-a", "routing_reason": ""},
    )

    [executed] = _run(_call({"query": "lime surrogate"}))

    assert executed["args"]["model_id"] == "model-a"


def test_without_a_selected_model_the_search_is_global(monkeypatch):
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": None, "routing_reason": ""},
    )

    [executed] = _run(_call({"query": "lime surrogate"}))

    assert "model_id" not in executed["args"]


def test_an_llm_supplied_model_id_does_not_change_the_search_scope(monkeypatch):
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": "model-a", "routing_reason": ""},
    )

    [executed] = _run(_call({"query": "lime surrogate", "model_id": "model-b"}))

    assert executed["args"]["model_id"] == "model-a"


def test_an_llm_supplied_model_id_cannot_widen_a_global_search(monkeypatch):
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": None, "routing_reason": ""},
    )

    [executed] = _run(_call({"query": "lime surrogate", "model_id": "model-b"}))

    assert "model_id" not in executed["args"]


def test_a_search_call_does_not_pick_the_turn_model():
    """Only XAI tools choose the model of a turn. A search alone never sets the turn model."""
    messages = [
        HumanMessage(content="What does the paper say?"),
        AIMessage(content="", tool_calls=[_call({"query": "x", "model_id": "model-b"})]),
    ]

    assert mw._turn_model_id(messages) is None
