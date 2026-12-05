"""Code-level checks on the tool loop, applied by create_agent middleware.

The model chooses which XAI tool to call. These hooks only decide whether a
chosen call may run. A refused call returns a ToolMessage with status
"not_executed" and the reason, so the model can fix the call or ask the user in
its own reply.
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, hook_config
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.config import get_stream_writer
from langgraph.prebuilt.tool_node import ToolCallRequest

from src.agent.context import XAIContext
from src.agent.llm_factory import create_llm
from src.agent.message_utils import (
    add_llm_name_metadata,
    normalize_ai_message_content,
    without_image_payloads,
)
from src.agent.model_routing import (
    MODEL_SENSITIVE_TOOLS,
    TURN_SCOPED_TOOLS,
    build_runtime_model_catalog,
    resolve_model_for_state,
)
from src.agent.plugins import Plugin, turn_plugins
from src.agent.thread_context import (
    IMAGE_INSTANCE_TOOL_NAMES,
    active_model_is_image,
    is_unsupported_multimodal_error,
    with_attachment_unavailable_notice,
    with_thread_image,
)
from src.config.prompts import resolve_system_prompt
from src.config.runtime_config import llm_config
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


MAX_MODEL_CALLS = 15
"""Model calls allowed in one user turn before the agent stops with a fixed reply."""

STEP_LIMIT_REPLY = (
    "I could not finish that request within the tool-step limit. "
    "Please narrow the question or ask about one thing at a time."
)


def stream_writer() -> StepWriter:
    """Writer for step events; a no-op outside a graph run (e.g. unit tests)."""
    try:
        return get_stream_writer()
    except RuntimeError:
        return _discard


def _run_context(request: ModelRequest) -> XAIContext | None:
    """The run context the client sent, or None when there is no runtime or no context."""
    return getattr(request.runtime, "context", None)


def _turn_model_calls(messages: list) -> int:
    return sum(1 for message in _turn_messages(messages) if isinstance(message, AIMessage))


def _linked_to_prompt(prompt: Any | None, call: Callable[[], Any]) -> Runnable:
    """A runnable that runs `call` as a parent run carrying the Langfuse prompt.

    Langfuse's LangChain handler links a generation to a prompt version only when a parent
    run has ``metadata["langfuse_prompt"]``. The agent injects the prompt through middleware,
    so there is no prompt-template step to hold it; this runnable is that parent. Without a
    Langfuse prompt it adds no metadata and the call behaves as before. A coroutine
    `call` returns an awaitable when used with ``ainvoke``.
    """

    async def acall(_: Any) -> Any:
        return await call()

    runnable = RunnableLambda(lambda _: call(), afunc=acall, name="system_prompt")
    if prompt is None:
        return runnable
    return runnable.with_config(metadata={"langfuse_prompt": prompt})


class TurnContext(AgentMiddleware):
    """Per-turn model, system prompt, thread image, step cap and reply normalization.

    The agent is built once. Everything that depends on the turn is set here, per
    request, from the graph state and the run context (`runtime.context`).
    """

    def __init__(self, plugins: Sequence[Plugin] = ()) -> None:
        super().__init__()
        self._plugins = tuple(plugins)

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if _turn_model_calls(list(state.get("messages", []))) >= MAX_MODEL_CALLS:
            reply = add_llm_name_metadata(
                AIMessage(content=STEP_LIMIT_REPLY), llm_config().agent_model
            )
            return {"messages": [reply], "jump_to": "end"}
        return None

    def _model_request(self, request, messages):
        """The request with this turn's model, prompt, tools and messages, plus the Langfuse
        prompt. Plugins decide the skills and the tools of this call; their history transforms
        shorten the messages the model sees."""
        catalog = request.state.get("model_catalog") or build_runtime_model_catalog()
        turn = turn_plugins(self._plugins)
        prompt_text, langfuse_prompt = resolve_system_prompt(catalog, turn.skills)
        view = without_image_payloads(messages)
        for plugin in self._plugins:
            if plugin.history is not None:
                view = plugin.history(view)
        overrides: dict[str, Any] = {
            "model": create_llm(),
            "system_message": SystemMessage(content=prompt_text),
            "messages": view,
        }
        if turn.hidden_tools:
            overrides["tools"] = [
                tool for tool in request.tools if _tool_name(tool) not in turn.hidden_tools
            ]
        return request.override(**overrides), langfuse_prompt

    def wrap_model_call(self, request, handler):
        context = _run_context(request)
        try:
            messages = with_thread_image(list(request.messages), context)
            run_request, prompt = self._model_request(request, messages)
            return _linked_to_prompt(prompt, lambda: handler(run_request)).invoke(None)
        except Exception as exc:
            if not is_unsupported_multimodal_error(exc):
                raise
            # The provider rejected image input: retry once with a text-only notice.
            fallback = with_attachment_unavailable_notice(list(request.messages), context)
            run_request, prompt = self._model_request(request, fallback)
            return _linked_to_prompt(prompt, lambda: handler(run_request)).invoke(None)

    async def awrap_model_call(self, request, handler):
        # The LangGraph server runs the agent asynchronously and rejects blocking file
        # I/O on the event loop, so the helpers that read files run in a worker thread.
        context = _run_context(request)
        try:
            messages = await asyncio.to_thread(with_thread_image, list(request.messages), context)
            run_request, prompt = await asyncio.to_thread(self._model_request, request, messages)
            return await _linked_to_prompt(prompt, lambda: handler(run_request)).ainvoke(None)
        except Exception as exc:
            if not is_unsupported_multimodal_error(exc):
                raise
            fallback = await asyncio.to_thread(
                with_attachment_unavailable_notice, list(request.messages), context
            )
            run_request, prompt = await asyncio.to_thread(self._model_request, request, fallback)
            return await _linked_to_prompt(prompt, lambda: handler(run_request)).ainvoke(None)

    def after_model(self, state, runtime):
        messages = list(state.get("messages", []))
        last = messages[-1] if messages else None
        if not isinstance(last, AIMessage):
            return None
        normalized = add_llm_name_metadata(
            normalize_ai_message_content(last), llm_config().agent_model
        )
        return {"messages": [normalized]}


def _tool_name(tool: Any) -> str | None:
    """Name of a bound tool: a BaseTool, or a provider tool dict."""
    if isinstance(tool, dict):
        return tool.get("name")
    return getattr(tool, "name", None)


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
                if call.get("name") in TURN_SCOPED_TOOLS:
                    continue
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
        "model_id": model_id,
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

    def _prepare(self, request: ToolCallRequest):
        """Return a refusal ToolMessage, or the request to run and the chosen model_id."""
        call = request.tool_call
        name = call["name"]
        messages = list(request.state.get("messages", []))
        active_image_id = request.state.get("active_image_id")
        writer = stream_writer()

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
        if name in TURN_SCOPED_TOOLS:
            # The turn's model is the only scope; an LLM-written model_id is dropped.
            args.pop("model_id", None)
            if model_id:
                args["model_id"] = model_id
        elif name in MODEL_SENSITIVE_TOOLS and model_id:
            args = {"model_id": model_id, **args}

        if name in IMAGE_INSTANCE_TOOL_NAMES and active_model_is_image(model_id):
            if active_image_id is None:
                return _not_executed(
                    call,
                    messages,
                    reason="This image model needs an image attached to the chat.",
                    instruction="Ask the user to attach an image in the chat input, then retry.",
                    missing=["chat_image"],
                )
            args["instance"] = {"instance_id": active_image_id}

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

        writer(
            {
                "ns": "step",
                "data": {"step": "running_tool", "label": f"Running: {name}", "tool": name},
            }
        )
        return request.override(tool_call={**call, "args": args}), model_id

    def wrap_tool_call(self, request: ToolCallRequest, handler):
        prepared = self._prepare(request)
        if isinstance(prepared, ToolMessage):
            return prepared
        run_request, model_id = prepared
        return _attach_model_used(handler(run_request), model_id)

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        # Async twin of wrap_tool_call. The checks read model files, so they run in a
        # worker thread instead of on the LangGraph server's event loop.
        prepared = await asyncio.to_thread(self._prepare, request)
        if isinstance(prepared, ToolMessage):
            return prepared
        run_request, model_id = prepared
        result = await handler(run_request)
        return await asyncio.to_thread(_attach_model_used, result, model_id)


class ToolSelectedEvents(AgentMiddleware):
    """Tell the frontend which tool the model picked, after each model call."""

    def after_model(self, state, runtime):
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and last.tool_calls:
            first = last.tool_calls[0]["name"]
            stream_writer()(
                {
                    "ns": "step",
                    "data": {"step": "tool_selected", "label": f"Using: {first}", "tool": first},
                }
            )
        return None
