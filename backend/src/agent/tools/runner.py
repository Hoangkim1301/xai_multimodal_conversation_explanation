"""Tool execution wrapper with step event emission."""

import json

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode
from langgraph.types import StreamWriter

from src.agent.state import AgentState
from src.agent.thread_context import inject_active_image_instance
from src.agent.tools.registry import TOOLS

_tool_node = ToolNode(TOOLS)


def run_tools(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Execute tool calls and emit a step event to the frontend.

    Wraps LangGraph's ToolNode to emit a ``running_tool`` custom event
    before delegating to the actual tool executor. The frontend uses
    this event to display "Running: tool_name" in the step indicator.
    """
    tool_names: list[str] = []
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            tool_names = [tc["name"] for tc in last.tool_calls]

    name = tool_names[0] if tool_names else "tool"
    writer({
        "ns": "step",
        "data": {
            "step": "running_tool",
            "label": f"Running: {name}",
            "tool": name,
        },
    })

    tool_state = inject_active_image_instance(state, config)
    tool_state = _inject_selected_model(tool_state)
    result = _tool_node.invoke(tool_state, config)
    return _attach_model_used(result, state)


def _attach_model_used(result: dict, state: AgentState) -> dict:
    """Add the selected model's public details to JSON tool results."""
    selected_model_id = state.get("selected_model_id")
    catalog = state.get("model_catalog") or []
    selected_model = next(
        (entry for entry in catalog if entry.get("model_id") == selected_model_id),
        None,
    )
    if selected_model is None:
        return result

    model_used = {
        "name": selected_model.get("name") or selected_model_id,
        "modality": selected_model.get("modality"),
        "model_type": selected_model.get("model_type"),
    }
    messages = result.get("messages")
    if not isinstance(messages, list):
        return result

    enriched_messages = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            enriched_messages.append(message)
            continue
        if message.name in {"glob_model_knowledge", "grep_model_knowledge"}:
            enriched_messages.append(message)
            continue

        try:
            content = json.loads(message.content)
        except (TypeError, json.JSONDecodeError):
            enriched_messages.append(message)
            continue

        if not isinstance(content, dict):
            enriched_messages.append(message)
            continue

        content["model_used"] = model_used
        enriched_messages.append(
            message.model_copy(update={"content": json.dumps(content)})
        )

    return {**result, "messages": enriched_messages}


__all__ = ["run_tools"]


def _inject_selected_model(state: AgentState) -> AgentState:
    """Fill the validated per-turn model ID into tool calls before execution."""
    selected_model_id = state.get("selected_model_id")
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    if not selected_model_id or not hasattr(last_message, "tool_calls"):
        return state
    tool_calls = []
    changed = False
    for call in last_message.tool_calls:
        if call.get("name") not in {
            "get_prediction", "get_llm_opinion", "get_model_information",
            "get_data_information", "get_output_information", "get_model_performance",
            "get_local_explanation", "get_global_explanation", "explain_why_not",
            "explain_how_to_be_that", "explain_how_to_still_be_this",
            "glob_model_knowledge", "grep_model_knowledge",
        }:
            tool_calls.append(call)
            continue
        args = {"model_id": selected_model_id, **call.get("args", {})}
        if args != call.get("args", {}):
            changed = True
        tool_calls.append({**call, "args": args})
    if not changed:
        return state
    updated = last_message.model_copy(update={"tool_calls": tool_calls})
    return {**state, "messages": [*messages[:-1], updated]}
