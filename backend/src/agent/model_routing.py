from __future__ import annotations

import logging
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.llm_factory import create_llm
from src.models import loader
from src.models.catalog import build_model_catalog

logger = logging.getLogger(__name__)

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
}


class RoutingCandidate(BaseModel):
    model_id: str
    reason: str = ""


class RoutingDecision(BaseModel):
    decision: Literal["select", "clarify", "stay"]
    selected_model_id: str | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    reason: str = ""
    candidate_models: list[RoutingCandidate] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------


def _invoke_router_llm(
    messages: list[BaseMessage],
    tool_calls: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    active_model_id: str | None,
) -> RoutingDecision:
    # Apply ``nostream`` to the complete structured-output runnable. LangGraph
    # emits message chunks even for ``invoke()`` calls, and tagging only the
    # underlying chat model can be lost when ``with_structured_output`` wraps it.
    llm = create_llm(disable_streaming=True).with_structured_output(
        RoutingDecision,
        method="function_calling",
    ).with_config(
        {"tags": ["nostream"]}
    )
    prompt_messages = [
        SystemMessage(
            content=(
                "You are a model-routing assistant for a multimodal XAI agent. "
                "Choose the single best uploaded model for the user's current request using only the supplied model catalog, "
                "tool call, and conversation context. "
                "Return 'select' when one model is clearly best, 'clarify' when multiple models remain plausible, "
                "and 'stay' only when the currently selected runtime model is still the best choice. "
                "Base your choice on semantic fit, not string overlap tricks. "
                "Use model names, dataset names, modality, labels, feature summaries, descriptions, and training notes together."
            )
        ),
        HumanMessage(content=_router_user_prompt(messages, tool_calls, catalog, active_model_id)),
    ]

    try:
        decision = llm.invoke(prompt_messages)
        if isinstance(decision, RoutingDecision):
            return decision
        return RoutingDecision.model_validate(decision)
    except Exception:
        from src.config.settings import settings

        logger.exception(
            "Model routing failed; using fallback. provider=%s base_url=%s "
            "model=%s active_model_id=%s tool_calls=%s catalog_model_ids=%s",
            settings.llm_provider,
            settings.llm_base_url,
            settings.agent_model,
            active_model_id,
            [call.get("name") for call in tool_calls],
            [entry.get("model_id") for entry in catalog],
        )
        if active_model_id:
            return RoutingDecision(
                decision="stay",
                selected_model_id=active_model_id,
                confidence="low",
                reason="Router fallback: could not complete structured model selection.",
            )
        return RoutingDecision(
            decision="clarify",
            confidence="low",
            reason="Router fallback: could not complete structured model selection.",
        )


def _router_user_prompt(
    messages: list[BaseMessage],
    tool_calls: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    active_model_id: str | None,
) -> str:
    user_text = _last_user_text(messages)
    tool_summary = [
        {
            "name": tool_call.get("name"),
            "args": tool_call.get("args", {}),
        }
        for tool_call in tool_calls
    ]
    return (
        f"Current active model id: {active_model_id or 'none'}\n\n"
        f"Latest user request:\n{user_text}\n\n"
        f"Planned tool calls:\n{tool_summary}\n\n"
        f"Model catalog:\n{catalog}\n\n"
        "Select one model if it is clearly best. "
        "If the request is ambiguous across models, return 'clarify' and include 2-3 candidate models with short reasons."
    )


def _resolve_candidates(
    candidates: list[RoutingCandidate],
    catalog_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for candidate in candidates[:3]:
        entry = catalog_by_id.get(candidate.model_id)
        if not entry:
            continue
        resolved.append(
            _candidate_payload(
                entry["model_id"],
                entry["name"],
                candidate.reason or "plausible match",
                entry.get("modality"),
                entry.get("dataset_name"),
            )
        )
    return resolved


def _candidate_payload(
    model_id: str,
    name: str,
    reason: str,
    modality: str | None = None,
    dataset_name: str | None = None,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "name": name,
        "modality": modality,
        "dataset_name": dataset_name,
        "reason": reason,
    }


def _last_user_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.content or "")
    return ""


# ---------------------------------------------------------------------------
# Main Functions
# ---------------------------------------------------------------------------


def build_runtime_model_catalog() -> list[dict[str, Any]]:
    return build_model_catalog()


def should_route_tool_call(state) -> bool:
    last_message = state["messages"][-1] if state.get("messages") else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return False
    return any(tc.get("name") in MODEL_SENSITIVE_TOOLS for tc in last_message.tool_calls)


def route_model_for_state(state) -> dict[str, Any]:
    catalog = build_runtime_model_catalog()
    active_record = loader.get_active()
    active_model_id = active_record.model_id if active_record else None

    base_result = {
        "routing_ok": True,
        "selected_model_id": active_model_id,
        "routing_reason": "",
        "routing_confidence": "none",
        "routing_candidates": [],
        "model_catalog": catalog,
    }

    if not catalog:
        return base_result

    if len(catalog) == 1:
        only = catalog[0]
        return {
            **base_result,
            "selected_model_id": only["model_id"],
            "routing_reason": f"Only registered model: {only['name']}",
            "routing_confidence": "high",
            "routing_candidates": [_candidate_payload(only["model_id"], only["name"], "only available model")],
        }

    last_message = state["messages"][-1] if state.get("messages") else None
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return base_result
    if not should_route_tool_call(state):
        return base_result

    decision = _invoke_router_llm(state.get("messages", []), last_message.tool_calls, catalog, active_model_id)
    catalog_by_id = {entry["model_id"]: entry for entry in catalog}

    if decision.decision == "select" and decision.selected_model_id in catalog_by_id:
        selected = catalog_by_id[decision.selected_model_id]
        return {
            **base_result,
            "selected_model_id": selected["model_id"],
            "routing_reason": decision.reason or f"Selected {selected['name']} from catalog metadata.",
            "routing_confidence": decision.confidence,
            "routing_candidates": _resolve_candidates(decision.candidate_models, catalog_by_id) or [
                _candidate_payload(selected["model_id"], selected["name"], decision.reason or "selected by router")
            ],
        }

    if decision.decision == "stay" and active_model_id in catalog_by_id:
        active = catalog_by_id[active_model_id]
        return {
            **base_result,
            "selected_model_id": active_model_id,
            "routing_reason": decision.reason or f"Staying on {active['name']}.",
            "routing_confidence": decision.confidence,
            "routing_candidates": _resolve_candidates(decision.candidate_models, catalog_by_id),
        }

    candidates = _resolve_candidates(decision.candidate_models, catalog_by_id)
    if not candidates and active_model_id in catalog_by_id:
        active = catalog_by_id[active_model_id]
        candidates = [_candidate_payload(active_model_id, active["name"], "current runtime model")]

    return {
        **base_result,
        "routing_ok": False,
        "selected_model_id": None,
        "routing_confidence": decision.confidence,
        "routing_reason": decision.reason or "Multiple models look plausible for this request.",
        "routing_candidates": candidates,
    }


def maybe_activate_selected_model(selected_model_id: str | None) -> bool:
    if not selected_model_id:
        return False
    active = loader.get_active()
    if active and active.model_id == selected_model_id:
        return False
    return loader.set_active(selected_model_id)
