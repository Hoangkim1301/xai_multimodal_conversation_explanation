"""search_documents searches every document (global), so the guard never routes it to a model."""

import json
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from src.agent import middleware as mw
from src.agent import model_routing as routing
from src.agent.middleware import XAIToolGuard
from src.agent.model_routing import MODEL_SENSITIVE_TOOLS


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


def test_search_is_not_a_model_sensitive_tool():
    assert "search_documents" not in MODEL_SENSITIVE_TOOLS


def test_the_selected_model_is_not_added_to_a_search(monkeypatch):
    monkeypatch.setattr(
        mw,
        "resolve_model_for_state",
        lambda state: {"routing_ok": True, "selected_model_id": "model-a", "routing_reason": ""},
    )

    [executed] = _run(_call({"query": "lime surrogate"}))

    assert executed["args"] == {"query": "lime surrogate"}


def test_a_search_is_not_refused_when_no_model_is_chosen_among_several(monkeypatch):
    """Search needs no model, so the routing refusal for model tools does not apply to it."""
    monkeypatch.setattr(routing.loader, "get_active", lambda: None)
    catalog = [{"model_id": "model-a", "name": "A"}, {"model_id": "model-b", "name": "B"}]
    state = {
        "messages": [
            HumanMessage(content="What does the paper say?"),
            AIMessage(content="", tool_calls=[_call({"query": "lime surrogate"})]),
        ],
        "model_catalog": catalog,
        "selected_model_id": None,
    }

    result = routing.resolve_model_for_state(state)

    assert result["routing_ok"] is True


def _run_with_scope(call: dict, available_ids: list[str]) -> list[dict]:
    """Run a call through the guard with the chat's model scope set to `available_ids`."""
    seen: list[dict] = []

    def handler(request: ToolCallRequest) -> ToolMessage:
        seen.append(request.tool_call)
        return ToolMessage(content=json.dumps({"ok": True}), tool_call_id="c1", name="x")

    messages = [HumanMessage(content="hi"), AIMessage(content="", tool_calls=[call])]
    runtime = SimpleNamespace(context=SimpleNamespace(available_model_ids=available_ids))
    state = {"messages": messages, "model_catalog": [], "selected_model_id": None}
    request = ToolCallRequest(tool_call=call, tool=None, state=state, runtime=runtime)
    XAIToolGuard().wrap_tool_call(request, handler)
    return seen


def test_a_search_runs_when_every_ml_model_is_switched_off():
    """With no model enabled in the chat, a search still runs; a model tool is refused."""
    [executed] = _run_with_scope(_call({"query": "lime surrogate"}), available_ids=[])

    assert executed["args"] == {"query": "lime surrogate"}


def test_a_model_tool_is_still_refused_when_every_ml_model_is_switched_off():
    call = {"id": "c1", "name": "get_prediction", "args": {"instance": {}}, "type": "tool_call"}

    assert _run_with_scope(call, available_ids=[]) == []


def test_a_search_call_does_not_pick_the_turn_model():
    """Only XAI tools choose the model of a turn. A search alone never sets the turn model."""
    messages = [
        HumanMessage(content="What does the paper say?"),
        AIMessage(content="", tool_calls=[_call({"query": "x"})]),
    ]

    assert mw._turn_model_id(messages) is None
