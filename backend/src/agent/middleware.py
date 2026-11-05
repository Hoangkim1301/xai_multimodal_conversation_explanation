"""Code-level checks on the tool loop, applied by create_agent middleware.

The model chooses which XAI tool to call. These hooks only decide whether a
chosen call may run. A refused call returns a ToolMessage with status
"not_executed" and the reason, so the model can fix the call or ask the user in
its own reply.
"""

import json
from collections.abc import Callable
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest

from src.agent.model_routing import (
    MODEL_SENSITIVE_TOOLS,
    build_runtime_model_catalog,
    resolve_model_for_state,
)
from src.agent.thread_context import IMAGE_INSTANCE_TOOL_NAMES, active_model_is_image
from src.conv.function_spec import FUNCTION_SPECS
from src.conv.validator import validate_args

MAX_REJECTED_TOOL_CALLS = 3
"""Refused calls allowed in one user turn before the model is told to stop calling tools."""

NOT_EXECUTED_STATUS = "not_executed"

_STOP_INSTRUCTION = (
    "Do not call tools again for this request. Reply to the user in plain text, "
    "say what is missing, and ask for it."
)


StepWriter = Callable[[dict], None]


def _discard(event: dict) -> None:
    """Default writer for unit tests that call the hooks outside a graph run."""


def _turn_messages(messages: list) -> list:
    """Messages since the last user message, i.e. the current turn."""
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            start = index + 1
    return messages[start:]


def _turn_model_id(messages: list) -> str | None:
    """The most recent model_id the model chose in this turn, if any."""
    for message in reversed(_turn_messages(messages)):
        if isinstance(message, AIMessage):
            for call in reversed(message.tool_calls or []):
                model_id = (call.get("args") or {}).get("model_id")
                if model_id:
                    return model_id
    return None


def _count_not_executed(messages: list) -> int:
    count = 0
    for message in _turn_messages(messages):
        if isinstance(message, ToolMessage):
            try:
                payload = json.loads(str(message.content))
            except ValueError:
                continue
            if isinstance(payload, dict) and payload.get("status") == NOT_EXECUTED_STATUS:
                count += 1
    return count


def _not_executed(
    call: dict,
    messages: list,
    *,
    reason: str,
    instruction: str,
    missing: list[str] | None = None,
    type_errors: list[str] | None = None,
) -> ToolMessage:
    exhausted = _count_not_executed(messages) >= MAX_REJECTED_TOOL_CALLS
    payload: dict[str, Any] = {
        "status": NOT_EXECUTED_STATUS,
        "tool": call["name"],
        "reason": reason,
        "instruction": _STOP_INSTRUCTION if exhausted else instruction,
    }
    if missing:
        payload["missing_args"] = missing
    if type_errors:
        payload["type_errors"] = type_errors
    return ToolMessage(
        content=json.dumps(payload),
        tool_call_id=call["id"],
        name=call["name"],
    )


def _attach_model_used(result: Any, model_id: str | None) -> Any:
    """Add the selected model's public details to JSON tool results."""
    entry = next(
        (item for item in build_runtime_model_catalog() if item.get("model_id") == model_id),
        None,
    )
    if not isinstance(result, ToolMessage) or entry is None:
        return result
    try:
        content = json.loads(str(result.content))
    except ValueError:
        return result
    if not isinstance(content, dict):
        return result
    content["model_used"] = {
        "name": entry.get("name") or model_id,
        "modality": entry.get("modality"),
        "model_type": entry.get("model_type"),
    }
    return result.model_copy(update={"content": json.dumps(content)})


class XAIToolGuard(AgentMiddleware):
    """Refuse tool calls that the code cannot run safely; run the rest.

    Checks, in order: model conflict or unknown model, missing image attachment
    for image tools, argument validation. Valid calls get the resolved model_id
    and the attached image instance, then run through the normal tool handler.
    """

    def __init__(self, active_image_id: str | None = None, writer: StepWriter = _discard) -> None:
        super().__init__()
        self.active_image_id = active_image_id
        self.writer = writer

    def wrap_tool_call(self, request: ToolCallRequest, handler):
        call = request.tool_call
        name = call["name"]
        messages = list(request.state.get("messages", []))

        routing = resolve_model_for_state(
            {"messages": messages, "selected_model_id": _turn_model_id(messages)}
        )
        if routing.get("routing_ok") is False:
            return _not_executed(
                call,
                messages,
                reason=routing.get("routing_reason") or "The model choice is ambiguous.",
                instruction="Ask the user which uploaded model to use, then continue.",
            )

        model_id = routing.get("selected_model_id")
        args = dict(call.get("args") or {})
        if name in MODEL_SENSITIVE_TOOLS and model_id:
            args = {"model_id": model_id, **args}

        if name in IMAGE_INSTANCE_TOOL_NAMES and active_model_is_image(model_id):
            if self.active_image_id is None:
                return _not_executed(
                    call,
                    messages,
                    reason="This image model needs an image attached to the chat.",
                    instruction="Ask the user to attach an image in the chat input, then retry.",
                    missing=["chat_image"],
                )
            args["instance"] = {"instance_id": self.active_image_id}

        if name in FUNCTION_SPECS:
            result = validate_args(args, name)
            if not result.valid:
                return _not_executed(
                    call,
                    messages,
                    reason="Required arguments are missing or invalid.",
                    instruction="Fix the arguments and call the tool again, "
                    "or ask the user for the missing values.",
                    missing=list(result.missing_args),
                    type_errors=list(result.type_errors),
                )

        self.writer(
            {
                "ns": "step",
                "data": {"step": "running_tool", "label": f"Running: {name}", "tool": name},
            }
        )
        result = handler(request.override(tool_call={**call, "args": args}))
        return _attach_model_used(result, model_id)


class ToolSelectedEvents(AgentMiddleware):
    """Tell the frontend which tool the model picked, after each model call."""

    def __init__(self, writer: StepWriter = _discard) -> None:
        super().__init__()
        self.writer = writer

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and last.tool_calls:
            first = last.tool_calls[0]["name"]
            self.writer(
                {
                    "ns": "step",
                    "data": {"step": "tool_selected", "label": f"Using: {first}", "tool": first},
                }
            )
        return None
