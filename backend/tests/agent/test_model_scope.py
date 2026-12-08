"""The run's available models: a subset of the registry the agent may see and use."""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime
from src.agent import model_routing, nodes
from src.agent.context import XAIContext, available_model_ids
from src.agent.nodes import prepare_turn
from src.models import loader

REGISTRY = [
    {"model_id": "m1", "name": "One", "modality": "tabular"},
    {"model_id": "m2", "name": "Two", "modality": "text"},
    {"model_id": "m3", "name": "Three", "modality": "image"},
]


def _state(model_id=None, **extra):
    args = {} if model_id is None else {"model_id": model_id}
    call = {"id": "c1", "name": "get_prediction", "args": args, "type": "tool_call"}
    return {
        "messages": [HumanMessage(content="hi"), AIMessage(content="", tool_calls=[call])],
        **extra,
    }


def _registry(monkeypatch, active="m1"):
    monkeypatch.setattr(model_routing, "build_model_catalog", lambda: [dict(m) for m in REGISTRY])
    monkeypatch.setattr(
        loader, "get_active", lambda: SimpleNamespace(model_id=active) if active else None
    )


def test_context_scope_defaults_to_all_models():
    assert available_model_ids(None) is None
    assert available_model_ids(XAIContext(thread_id="t")) is None
    assert available_model_ids(XAIContext(available_model_ids=[])) == []


def test_catalog_is_limited_to_the_available_ids(monkeypatch):
    _registry(monkeypatch)

    assert [m["model_id"] for m in model_routing.build_runtime_model_catalog()] == [
        "m1",
        "m2",
        "m3",
    ]
    assert [m["model_id"] for m in model_routing.build_runtime_model_catalog(["m3", "m1"])] == [
        "m1",
        "m3",
    ]
    assert model_routing.build_runtime_model_catalog([]) == []


def test_prepare_turn_writes_only_the_available_models(monkeypatch):
    _registry(monkeypatch)
    monkeypatch.setattr(nodes, "get_active_image_instance_id", lambda context: None)
    context = XAIContext(thread_id="t", available_model_ids=["m2"])

    update = prepare_turn({"messages": []}, Runtime(context=context))

    assert [m["model_id"] for m in update["model_catalog"]] == ["m2"]


def test_a_model_outside_the_scope_is_unknown(monkeypatch):
    _registry(monkeypatch)
    scoped = model_routing.build_runtime_model_catalog(["m1"])

    result = model_routing.resolve_model_for_state(_state("m2", model_catalog=scoped))

    assert result["routing_ok"] is False
    assert result["routing_reason"] == "Unknown model ID: m2."


def test_the_single_available_model_is_used_without_a_model_id(monkeypatch):
    _registry(monkeypatch, active="m1")
    scoped = model_routing.build_runtime_model_catalog(["m3"])

    result = model_routing.resolve_model_for_state(_state(model_catalog=scoped))

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "m3"


def test_the_active_model_is_not_a_fallback_outside_the_scope(monkeypatch):
    _registry(monkeypatch, active="m1")
    scoped = model_routing.build_runtime_model_catalog(["m2", "m3"])

    result = model_routing.resolve_model_for_state(_state(model_catalog=scoped))

    assert result["routing_ok"] is False
    assert result["selected_model_id"] is None


def test_the_agent_still_picks_among_several_available_models(monkeypatch):
    _registry(monkeypatch)
    scoped = model_routing.build_runtime_model_catalog(["m2", "m3"])

    result = model_routing.resolve_model_for_state(_state("m3", model_catalog=scoped))

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "m3"


def test_all_models_off_refuses_the_call(monkeypatch):
    _registry(monkeypatch)

    result = model_routing.resolve_model_for_state(_state(model_catalog=[], models_restricted=True))

    assert result["routing_ok"] is False
    assert "turned off" in result["routing_reason"]


def test_an_empty_registry_without_a_scope_still_reaches_validation(monkeypatch):
    monkeypatch.setattr(model_routing, "build_model_catalog", lambda: [])
    monkeypatch.setattr(loader, "get_active", lambda: None)

    result = model_routing.resolve_model_for_state(_state(model_catalog=[]))

    assert result["routing_ok"] is True
    assert result["selected_model_id"] is None
