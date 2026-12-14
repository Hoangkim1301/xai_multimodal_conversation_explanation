"""Deterministic per-turn model resolution."""

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage

from src.models import loader
from src.models.catalog import build_model_catalog

MODEL_SENSITIVE_TOOLS = {
    "get_prediction",
    "get_llm_opinion",
    "get_model_information",
    "get_data_information",
    "get_output_information",
    "get_model_performance",
    "get_local_explanation",
    "get_global_explanation",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    # Plugin tool (src/rag/plugin.py): its scope is the selected model's documents.
    "search_documents",
}

# Sensitive tools whose model_id argument is not a routing request. Their scope is the turn's
# selected model, which the guard writes over whatever the model put in the call.
TURN_SCOPED_TOOLS = {"search_documents"}


def build_runtime_model_catalog(available_ids: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """The registered models, limited to `available_ids` when given (`None` keeps all)."""
    catalog = build_model_catalog()
    if available_ids is None:
        return catalog
    allowed = set(available_ids)
    return [entry for entry in catalog if entry["model_id"] in allowed]


def resolve_model_for_state(state) -> dict[str, Any]:
    """Resolve model IDs emitted by the main model for the current turn.

    Returns `routing_ok` (False refuses the tool call), `selected_model_id` and
    `routing_reason` (the text the model sees in a refusal).

    `state["model_catalog"]` is the turn's catalog, already limited to the run's available
    models; it is built from disk only when absent. `state["models_restricted"]` is true when
    the client limited the models, which turns an empty catalog into a refusal: the models
    exist but are all switched off, and a tool must not fall back to the manual active model.
    """
    catalog = state.get("model_catalog")
    if catalog is None:
        catalog = build_runtime_model_catalog()
    catalog_by_id = {entry["model_id"]: entry for entry in catalog}
    active = loader.get_active()
    # The manual active model is only a fallback while it is inside the available models.
    active_model_id = active.model_id if active and active.model_id in catalog_by_id else None
    state_model_id = state.get("selected_model_id")
    fallback_model_id = state_model_id if state_model_id in catalog_by_id else active_model_id
    base = {
        "routing_ok": True,
        "selected_model_id": fallback_model_id,
        "routing_reason": "Using the manually active model as fallback.",
    }
    # An empty catalog is not refused: argument validation still gives the user a
    # clarification instead of an early routing exit.
    if not catalog and state.get("models_restricted"):
        return _refusal(
            "All models are turned off for this chat, so no tool can run. "
            "Tell the user to turn on at least one model."
        )
    if not catalog:
        return {
            **base,
            "selected_model_id": None,
            "routing_reason": "No uploaded models are available.",
        }

    calls = _model_sensitive_calls(state.get("messages", []))
    requested_ids = _model_ids_in(calls)
    # Checked before the single-model shortcut: a corrupted ID is refused even when
    # there is only one model to fall back to. The guard does not fuzzy-match IDs.
    unknown_ids = sorted(model_id for model_id in requested_ids if model_id not in catalog_by_id)
    if unknown_ids:
        return _refusal(f"Unknown model ID: {unknown_ids[0]}.")

    if len(catalog) == 1:
        only = catalog[0]
        return {
            **base,
            "selected_model_id": only["model_id"],
            "routing_reason": f"Only registered model: {only['name']}.",
        }

    if not calls:
        return base

    if len(requested_ids) > 1:
        return _refusal("The same turn requested multiple models.")

    if requested_ids:
        selected_id = next(iter(requested_ids))
        name = catalog_by_id[selected_id].get("name", selected_id)
        return {
            **base,
            "selected_model_id": selected_id,
            "routing_reason": f"Selected by the main model: {name}.",
        }

    if fallback_model_id is None:
        return _refusal("Choose an uploaded model before using this tool.")
    name = catalog_by_id[fallback_model_id].get("name", fallback_model_id)
    return {**base, "routing_reason": f"Using manually active model: {name}."}


def _refusal(reason: str) -> dict[str, Any]:
    return {"routing_ok": False, "selected_model_id": None, "routing_reason": reason}


def _model_sensitive_calls(messages: list) -> list[dict[str, Any]]:
    """Model-sensitive tool calls of the last AI message, or an empty list."""
    last_message = messages[-1] if messages else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return []
    return [
        call
        for call in last_message.tool_calls
        if call.get("name") in MODEL_SENSITIVE_TOOLS and call.get("name") not in TURN_SCOPED_TOOLS
    ]


def _model_ids_in(calls: list[dict[str, Any]]) -> set[str]:
    return {
        call.get("args", {}).get("model_id")
        for call in calls
        if call.get("args", {}).get("model_id")
    }
