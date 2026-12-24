"""Code-level checks on the tool loop, applied by create_agent middleware.

The model chooses which XAI tool to call. These hooks only decide whether a
chosen call may run. A refused call returns a ToolMessage with status
"not_executed" and the reason, so the model can fix the call or ask the user in
its own reply.
"""

import asyncio
import json
import logging
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.config import get_stream_writer
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt.tool_node import ToolCallRequest

from src.agent.context import available_model_ids, llm_model, prompt_label
from src.agent.llm_factory import create_llm
from src.agent.message_utils import without_image_payloads
from src.agent.model_routing import (
    MODEL_SENSITIVE_TOOLS,
    build_runtime_model_catalog,
    resolve_model_for_state,
)
from src.agent.plugins import Plugin, turn_plugins
from src.agent.thread_context import (
    IMAGE_INSTANCE_TOOL_NAMES,
    active_model_is_image,
    is_unsupported_multimodal_error,
    last_human_index,
    with_attachment_unavailable_notice,
    with_thread_image,
)
from src.config.prompts import resolve_system_prompt
from src.config.runtime_config import coding_enabled, supports_thinking_toggle, thinking_enabled
from src.config.settings import settings
from src.conv.function_spec import FUNCTION_SPECS
from src.conv.validator import validate_args

logger = logging.getLogger(__name__)

MAX_REJECTED_TOOL_CALLS = 3
"""Refused calls allowed in one user turn before the model is told to stop calling tools."""

MAX_MODEL_CALLS = 15
"""Model calls allowed in one user turn before the agent stops with a fixed reply."""

UNGUARDED_TOOLS = frozenset(
    {
        "bash",
        "render_spec",
        "load_skill",
        "build_widget",
        "edit_widget",
        "task",
        "task_status",
        "memory",
    }
)
"""Tools the guard lets through untouched: they have no model, image or FunctionSpec
(``bash``, ``render_spec``, ``load_skill``, the widget tools, ``task`` and ``task_status`` of
the subagents plugin and ``memory`` of the memory plugin; tests keep them equal)."""


def max_model_calls() -> int:
    """The turn's model-call cap: ``CODING_MAX_MODEL_CALLS`` when coding is on, else 15."""
    return settings.coding_max_model_calls if coding_enabled() else MAX_MODEL_CALLS


STEP_LIMIT_REPLY = (
    "I could not finish that request within the tool-step limit. "
    "Please narrow the question or ask about one thing at a time."
)

NOT_EXECUTED_STATUS = "not_executed"

_MAX_TOOL_ERROR_CHARS = 300
"""Characters of a tool exception's message that are passed back to the model."""

_warned_unspecified_tools: set[str] = set()
"""Tool names already logged as lacking a FunctionSpec. Process-wide, so each warns once."""

_STOP_INSTRUCTION = (
    "Do not call tools again for this request. Reply to the user in plain text, "
    "say what is missing, and ask for it."
)


def _discard(event: dict) -> None:
    """Default writer for unit tests that call the hooks outside a graph run."""


def stream_writer() -> Callable[[dict], None]:
    """Writer for step events; a no-op outside a graph run (e.g. unit tests)."""
    try:
        return get_stream_writer()
    except RuntimeError:
        return _discard


def _turn_model_calls(messages: list) -> int:
    return sum(1 for message in _turn_messages(messages) if isinstance(message, AIMessage))


def _estimated_tokens(text: str) -> int:
    """Four characters per token: a rough count, good enough for a usage breakdown."""
    return len(text) // 4


def with_context_split(response: Any, request: Any) -> Any:
    """Put an estimate of the system prompt and tool schemas on the reply's AI message.

    The server reports one total per call. The composer's context ring splits it into system
    prompt, tools and messages; the first two are estimated here from what was sent, and the
    messages share is the reported total minus them (`additional_kwargs["context_split"]`).
    Never raises: a failed estimate leaves the reply as it was.
    """
    try:
        messages = getattr(response, "result", None)
        replies = [m for m in (messages if messages is not None else [response]) if m]
        replies = [m for m in replies if isinstance(m, AIMessage)]
        if not replies:
            return response
        prompt = request.system_message
        system = _estimated_tokens(str(prompt.content)) if prompt else 0
        schemas = [
            tool if isinstance(tool, dict) else convert_to_openai_tool(tool)
            for tool in request.tools or []
        ]
        split = {"system": system, "tools": _estimated_tokens(json.dumps(schemas, default=str))}
        model = getattr(getattr(request, "model", None), "model_name", None)
        for reply in replies:
            reply.additional_kwargs["context_split"] = split
            # Saved with the message, so the UI names the model that wrote this reply.
            if isinstance(model, str):
                reply.additional_kwargs["llm_model"] = model
    except Exception:  # noqa: BLE001 - a usage estimate must never break a model call
        logger.debug("Could not estimate the context split", exc_info=True)
    return response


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
    """Per-turn model, system prompt, thread image, and step cap.

    The agent is built once. Everything that depends on the turn is set here, per
    request, from the graph state and the run context (`runtime.context`).
    """

    def __init__(self, plugins: Sequence[Plugin] = ()) -> None:
        super().__init__()
        self._plugins = tuple(plugins)

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        if _turn_model_calls(list(state.get("messages", []))) >= max_model_calls():
            return {"messages": [AIMessage(content=STEP_LIMIT_REPLY)], "jump_to": "end"}
        return None

    def _model_request(self, request, messages):
        """The request with this turn's model, prompt, tools and messages, plus the Langfuse
        prompt. Plugins decide the skills and the tools of this call; their history transforms
        shorten the messages the model sees."""
        catalog = request.state.get("model_catalog")
        if catalog is None:
            catalog = build_runtime_model_catalog(available_model_ids(request.runtime.context))
        turn = turn_plugins(self._plugins)
        prompt_text, langfuse_prompt = resolve_system_prompt(
            catalog, turn.skills, prompt_label(request.runtime.context)
        )
        view = without_image_payloads(messages)
        for plugin in self._plugins:
            if plugin.history is not None:
                view = plugin.history(view)
        model = llm_model(request.runtime.context)
        thinking_off = not thinking_enabled() and supports_thinking_toggle(model)
        overrides: dict[str, Any] = {
            "model": create_llm(model=model, reasoning=not thinking_off, effort_off="none"),
            "system_message": SystemMessage(content=prompt_text),
            "messages": view,
        }
        if turn.hidden_tools:
            overrides["tools"] = [
                tool for tool in request.tools if _tool_name(tool) not in turn.hidden_tools
            ]
        return request.override(**overrides), langfuse_prompt

    def wrap_model_call(self, request, handler):
        context = request.runtime.context
        try:
            messages = with_thread_image(list(request.messages), context)
            run_request, prompt = self._model_request(request, messages)
            response = _linked_to_prompt(prompt, lambda: handler(run_request)).invoke(None)
            return with_context_split(response, run_request)
        except Exception as exc:
            if not is_unsupported_multimodal_error(exc):
                raise
            # The provider rejected image input: retry once with a text-only notice.
            fallback = with_attachment_unavailable_notice(list(request.messages), context)
            run_request, prompt = self._model_request(request, fallback)
            response = _linked_to_prompt(prompt, lambda: handler(run_request)).invoke(None)
            return with_context_split(response, run_request)

    async def awrap_model_call(self, request, handler):
        # The LangGraph server runs the agent asynchronously and rejects blocking file
        # I/O on the event loop, so the helpers that read files run in a worker thread.
        context = request.runtime.context
        try:
            messages = await asyncio.to_thread(with_thread_image, list(request.messages), context)
            run_request, prompt = await asyncio.to_thread(self._model_request, request, messages)
            response = await _linked_to_prompt(prompt, lambda: handler(run_request)).ainvoke(None)
            return with_context_split(response, run_request)
        except Exception as exc:
            if not is_unsupported_multimodal_error(exc):
                raise
            fallback = await asyncio.to_thread(
                with_attachment_unavailable_notice, list(request.messages), context
            )
            run_request, prompt = await asyncio.to_thread(self._model_request, request, fallback)
            response = await _linked_to_prompt(prompt, lambda: handler(run_request)).ainvoke(None)
            return with_context_split(response, run_request)


def _tool_name(tool: Any) -> str | None:
    """Name of a bound tool: a BaseTool, or a provider tool dict."""
    if isinstance(tool, dict):
        return tool.get("name")
    return getattr(tool, "name", None)


def _turn_messages(messages: list) -> list:
    """Messages since the last user message, i.e. the current turn."""
    index = last_human_index(messages)
    return messages[0 if index is None else index + 1 :]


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


def _tool_error(call: dict, exc: Exception) -> ToolMessage:
    """Turn an exception raised inside a tool into a result the model can relay.

    The tool did run, so this is not a `not_executed` refusal.
    """
    logger.exception("Tool %r raised an exception.", call["name"])
    message = str(exc)[:_MAX_TOOL_ERROR_CHARS]
    return ToolMessage(
        content=json.dumps({"error": f"{call['name']} failed: {type(exc).__name__}: {message}"}),
        tool_call_id=call["id"],
        name=call["name"],
    )


def _warn_unspecified_tool(name: str) -> None:
    """Log once per name that a tool has no FunctionSpec, so its arguments are not validated."""
    if name in _warned_unspecified_tools:
        return
    _warned_unspecified_tools.add(name)
    logger.warning(
        "Tool %r has no FunctionSpec, so its arguments are not validated. "
        "Add it to FUNCTION_SPECS, or check for a hallucinated tool name.",
        name,
    )


def _attach_model_used(result: Any, model_id: str | None, catalog: list[dict] | None = None) -> Any:
    """Add the selected model's public details to JSON tool results.

    `catalog` is the turn's catalog from the run state. It is read from disk only when absent.
    """
    if model_id is None or not isinstance(result, ToolMessage):
        return result
    if catalog is None:
        catalog = build_runtime_model_catalog()
    entry = next((item for item in catalog if item.get("model_id") == model_id), None)
    if entry is None:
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
    ``unguarded`` adds tool names (of plugins marked ``unguarded``) to ``UNGUARDED_TOOLS``.
    """

    def __init__(self, unguarded: Iterable[str] = ()) -> None:
        super().__init__()
        self.unguarded = UNGUARDED_TOOLS | frozenset(unguarded)

    def _prepare(self, request: ToolCallRequest):
        """Return a refusal ToolMessage, or the request to run and the chosen model_id."""
        call = request.tool_call
        name = call["name"]
        messages = list(request.state.get("messages", []))
        active_image_id = request.state.get("active_image_id")
        writer = stream_writer()

        if name in self.unguarded:
            writer(
                {
                    "ns": "step",
                    "data": {"step": "running_tool", "label": f"Running: {name}", "tool": name},
                }
            )
            return request, None

        scope = available_model_ids(getattr(request.runtime, "context", None))
        catalog = request.state.get("model_catalog")
        if catalog is None:
            catalog = build_runtime_model_catalog(scope)
        # Only model tools are routed. A tool without a model (document search) must still run
        # when every model is switched off, so it skips the "All models are turned off" refusal.
        if name in MODEL_SENSITIVE_TOOLS:
            routing = resolve_model_for_state(
                {
                    "messages": messages,
                    "selected_model_id": _turn_model_id(messages),
                    "model_catalog": catalog,
                    "models_restricted": scope is not None,
                }
            )
        else:
            routing = {"routing_ok": True, "selected_model_id": None}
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
            args = {**args, "model_id": model_id}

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
        else:
            # Run the call anyway: refusing would block tools registered without a spec, and
            # ToolNode already answers hallucinated names with an error message.
            _warn_unspecified_tool(name)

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
        try:
            result = handler(run_request)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return _tool_error(run_request.tool_call, exc)
        return _attach_model_used(result, model_id, request.state.get("model_catalog"))

    async def awrap_tool_call(self, request: ToolCallRequest, handler):
        # Async twin of wrap_tool_call. The checks read model files, so they run in a
        # worker thread instead of on the LangGraph server's event loop.
        prepared = await asyncio.to_thread(self._prepare, request)
        if isinstance(prepared, ToolMessage):
            return prepared
        run_request, model_id = prepared
        try:
            result = await handler(run_request)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return _tool_error(run_request.tool_call, exc)
        return await asyncio.to_thread(
            _attach_model_used, result, model_id, request.state.get("model_catalog")
        )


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
