from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from src.agent import model_routing
from src.agent.tools.runner import _inject_selected_model
from src.models import loader


def _state(tool_name="get_model_information", model_id=None):
    args = {} if model_id is None else {"model_id": model_id}
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": tool_name,
                        "args": args,
                        "type": "tool_call",
                    }
                ],
            )
        ]
    }


def test_main_model_selection_is_resolved_without_llm(monkeypatch):
    catalog = [
        {"model_id": "tabular-1", "name": "Tabular", "modality": "tabular"},
        {"model_id": "text-1", "name": "Text", "modality": "text"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="tabular-1"))

    result = model_routing.resolve_model_for_state(_state(model_id="text-1"))

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "text-1"
    assert "main model" in result["routing_reason"]


def test_missing_model_id_uses_manual_active_model(monkeypatch):
    catalog = [
        {"model_id": "tabular-1", "name": "Tabular", "modality": "tabular"},
        {"model_id": "text-1", "name": "Text", "modality": "text"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="tabular-1"))

    result = model_routing.resolve_model_for_state(_state())

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "tabular-1"


def test_tabular_prediction_is_not_rejected_as_an_image_tool(monkeypatch):
    catalog = [
        {"model_id": "diabetes-1", "name": "Diabetes", "modality": "tabular"},
        {"model_id": "image-1", "name": "Images", "modality": "image"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="diabetes-1"))

    result = model_routing.resolve_model_for_state(
        _state(tool_name="get_prediction", model_id="diabetes-1")
    )

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "diabetes-1"


def test_text_local_explanation_is_not_rejected_as_an_image_tool(monkeypatch):
    catalog = [
        {"model_id": "text-1", "name": "Text", "modality": "text"},
        {"model_id": "image-1", "name": "Images", "modality": "image"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="text-1"))

    result = model_routing.resolve_model_for_state(
        _state(tool_name="get_local_explanation", model_id="text-1")
    )

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "text-1"


def test_unknown_model_id_is_rejected(monkeypatch):
    catalog = [
        {"model_id": "tabular-1", "name": "Tabular", "modality": "tabular"},
        {"model_id": "text-1", "name": "Text", "modality": "text"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="tabular-1"))

    result = model_routing.resolve_model_for_state(_state(model_id="missing"))

    assert result["routing_ok"] is False
    assert result["selected_model_id"] is None


@pytest.mark.parametrize("tool_name", ["glob_model_knowledge", "grep_model_knowledge"])
def test_knowledge_tools_receive_the_validated_selected_model(tool_name, monkeypatch):
    catalog = [
        {"model_id": "tabular-1", "name": "Tabular", "modality": "tabular"},
        {"model_id": "text-1", "name": "Text", "modality": "text"},
    ]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="tabular-1"))

    route = model_routing.resolve_model_for_state(_state(tool_name, model_id="text-1"))
    tool_state = {**_state(tool_name), "selected_model_id": route["selected_model_id"]}
    injected = _inject_selected_model(tool_state)

    assert tool_name in model_routing.MODEL_SENSITIVE_TOOLS
    assert route["selected_model_id"] == "text-1"
    assert injected["messages"][-1].tool_calls[0]["args"]["model_id"] == "text-1"
