"""Deterministic per-turn model resolution."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from src.models import loader
from src.models.catalog import build_model_catalog

MODEL_SENSITIVE_TOOLS = {
    "get_prediction", "get_llm_opinion", "get_model_information",
    "get_data_information", "get_output_information", "get_model_performance",
    "get_local_explanation", "get_global_explanation", "explain_why_not",
    "explain_how_to_be_that", "explain_how_to_still_be_this",
}
IMAGE_TOOLS = {"get_prediction", "get_local_explanation", "explain_why_not"}

from pydantic import BaseModel, Field
from typing import Literal

class RoutingCandidate(BaseModel):
    model_id: str
    reason: str = ""

class RoutingDecision(BaseModel):
    decision: Literal["select", "clarify", "stay"]
    selected_model_id: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    reason: str = ""
    candidate_models: list[RoutingCandidate] = Field(default_factory=list)




def build_runtime_model_catalog() -> list[dict[str, Any]]:
    return build_model_catalog()


def resolve_model_for_state(state) -> dict[str, Any]:
    """Resolve model IDs emitted by the main model for the current turn."""
    catalog = build_runtime_model_catalog()
    catalog_by_id = {entry["model_id"]: entry for entry in catalog}
    active = loader.get_active()
    active_model_id = active.model_id if active else None
    state_model_id = state.get("selected_model_id")
    fallback_model_id = state_model_id if state_model_id in catalog_by_id else active_model_id
    base = {
        "routing_ok": bool(catalog),
        "selected_model_id": fallback_model_id,
        "routing_reason": "Using the manually active model as fallback.",
        "routing_confidence": "medium" if active_model_id else "low",
        "routing_candidates": [],
        "model_catalog": catalog,
    }
    if not catalog:
        return {**base, "selected_model_id": None, "routing_reason": "No uploaded models are available."}
    if len(catalog) == 1:
        only = catalog[0]
        return {
            **base,
            "selected_model_id": only["model_id"],
            "routing_reason": f"Only registered model: {only['name']}.",
            "routing_confidence": "high",
        }

    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return base
    calls = [call for call in last_message.tool_calls if call.get("name") in MODEL_SENSITIVE_TOOLS]
    if not calls:
        return base

    requested_ids = {
        call.get("args", {}).get("model_id")
        for call in calls
        if call.get("args", {}).get("model_id")
    }
    unknown_ids = sorted(model_id for model_id in requested_ids if model_id not in catalog_by_id)
    if unknown_ids:
        return {**base, "routing_ok": False, "selected_model_id": None,
                "routing_reason": f"Unknown model ID: {unknown_ids[0]}."}
    if len(requested_ids) > 1:
        return {**base, "routing_ok": False, "selected_model_id": None,
                "routing_reason": "The same turn requested multiple models.",
                "routing_candidates": _candidate_payloads(requested_ids, catalog_by_id)}

    selected_id = next(iter(requested_ids), fallback_model_id)
    if selected_id is None:
        return {**base, "routing_ok": False, "selected_model_id": None,
                "routing_reason": "Choose an uploaded model before using this tool."}

    selected = catalog_by_id[selected_id]
    incompatible = [
        call["name"] for call in calls
        if call["name"] in IMAGE_TOOLS and selected.get("modality") not in {"image", "unknown"}
    ]
    if incompatible:
        return {**base, "routing_ok": False, "selected_model_id": None,
                "routing_reason": (f"{selected.get('name', selected_id)} is not an image model for "
                                    f"{', '.join(incompatible)}.")}

    explicit = bool(requested_ids)
    return {
        **base,
        "selected_model_id": selected_id,
        "routing_reason": (f"Selected by the main model: {selected.get('name', selected_id)}."
                           if explicit else f"Using manually active model: {selected.get('name', selected_id)}."),
        "routing_confidence": "high" if explicit else "medium",
    }


def _candidate_payloads(model_ids, catalog_by_id):
    return [
        {"model_id": model_id, "name": catalog_by_id[model_id].get("name", model_id),
         "modality": catalog_by_id[model_id].get("modality"),
         "dataset_name": catalog_by_id[model_id].get("dataset_name"),
         "reason": "Selected by the main model in this turn."}
        for model_id in model_ids if model_id in catalog_by_id
    ]


route_model_for_state = resolve_model_for_state