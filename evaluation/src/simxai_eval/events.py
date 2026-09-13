from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from datetime import date, datetime
from enum import Enum
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from simxai_eval.contracts import NormalizedEvent, TraceEvent


class ObservedToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    tool_call_id: str | None = None
    selected_model_id: str | None = None


class ObservedToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    payload: Any
    tool_call_id: str | None = None


class ObservedTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_calls: list[ObservedToolCall] = Field(default_factory=list)
    tool_results: list[ObservedToolResult] = Field(default_factory=list)
    validate_updates: list[dict[str, Any]] = Field(default_factory=list)
    custom_steps: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: str = ""
    errors: list[str] = Field(default_factory=list)


class ObservedTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tool_calls: list[ObservedToolCall] = Field(default_factory=list)
    tool_results: list[ObservedToolResult] = Field(default_factory=list)
    validate_updates: list[dict[str, Any]] = Field(default_factory=list)
    custom_steps: list[dict[str, Any]] = Field(default_factory=list)
    final_answer: str = ""
    errors: list[str] = Field(default_factory=list)
    turns: list[ObservedTurn] = Field(default_factory=list)


CanonicalTraceEvent = TraceEvent


def build_canonical_trace(
    public_inputs: list[dict[str, Any]],
    observed: ObservedTrace | Sequence[ObservedTrace],
    durations_ms: list[float],
) -> list[CanonicalTraceEvent]:
    """Build a chronological human-review trace without raw state snapshots."""
    events: list[CanonicalTraceEvent] = []

    def add(
        kind: str,
        payload: Any,
        elapsed: float | None = None,
    ) -> None:
        events.append(
            CanonicalTraceEvent(
                sequence=len(events) + 1,
                kind=kind,
                payload=payload,
                elapsed_ms=elapsed,
            )
        )

    observations = (
        [observed] if isinstance(observed, ObservedTrace) else list(observed)
    )
    for index in range(max(len(public_inputs), len(observations))):
        if index < len(public_inputs):
            add("user_message", public_inputs[index])
        if index >= len(observations):
            continue
        turn = observations[index]
        for step in turn.custom_steps:
            add("agent_step", {"type": "custom", "data": step})
        for update in turn.validate_updates:
            add("agent_step", {"type": "validate", "data": update})
        for call in turn.tool_calls:
            add("tool_call", call.model_dump(mode="json"))
        for result in turn.tool_results:
            add("tool_result", result.model_dump(mode="json"))
        if turn.final_answer:
            add("assistant_message", {"content": turn.final_answer})
        for error in turn.errors:
            add("error", {"message": error})
        duration = durations_ms[index] if index < len(durations_ms) else None
        add(
            "turn_complete",
            {"status": "error" if turn.errors else "completed"},
            duration,
        )
    return events


def load_observed_trace(events: list[CanonicalTraceEvent]) -> ObservedTrace:
    trace = ObservedTrace()
    current_turn: ObservedTurn | None = None

    def ensure_turn() -> ObservedTurn:
        nonlocal current_turn
        if current_turn is None:
            current_turn = ObservedTurn()
        return current_turn

    def finish_turn() -> None:
        nonlocal current_turn
        if current_turn is not None:
            trace.turns.append(current_turn)
            current_turn = None

    for event in events:
        if event.kind == "user_message":
            finish_turn()
            current_turn = ObservedTurn()
        elif event.kind == "tool_call":
            call = ObservedToolCall.model_validate(event.payload)
            trace.tool_calls.append(call)
            ensure_turn().tool_calls.append(call)
        elif event.kind == "tool_result":
            result = ObservedToolResult.model_validate(event.payload)
            trace.tool_results.append(result)
            ensure_turn().tool_results.append(result)
        elif event.kind == "agent_step" and isinstance(event.payload, Mapping):
            data = event.payload.get("data", {})
            if event.payload.get("type") == "validate" and isinstance(data, Mapping):
                update = dict(data)
                trace.validate_updates.append(update)
                ensure_turn().validate_updates.append(update)
            elif isinstance(data, Mapping):
                step = dict(data)
                trace.custom_steps.append(step)
                ensure_turn().custom_steps.append(step)
        elif event.kind == "assistant_message" and isinstance(event.payload, Mapping):
            answer = str(event.payload.get("content", ""))
            trace.final_answer = answer
            ensure_turn().final_answer = answer
        elif event.kind == "error" and isinstance(event.payload, Mapping):
            error = str(event.payload.get("message", ""))
            trace.errors.append(error)
            ensure_turn().errors.append(error)
        elif event.kind == "turn_complete":
            finish_turn()
    finish_turn()
    return trace


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _json_safe(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _json_safe(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(item) for item in value]
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, bytearray):
        return {"base64": base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return {
            str(key): _json_safe(item)
            for key, item in vars(value).items()
            if not str(key).startswith("_")
        }
    return str(value)


def normalize_chunk(
    sequence: int,
    chunk: Any,
    elapsed_ms: float,
) -> NormalizedEvent:
    event_type = _field(chunk, "event")
    if not isinstance(event_type, str) or not event_type:
        raise ValueError("Stream chunk is missing a non-empty event name")
    namespace = _field(chunk, "namespace", _field(chunk, "ns", []))
    if namespace is None:
        namespace = []
    elif isinstance(namespace, str):
        namespace = [namespace]
    else:
        namespace = list(namespace)
    return NormalizedEvent(
        sequence=sequence,
        event_type=event_type,
        elapsed_ms=elapsed_ms,
        namespace=[str(item) for item in namespace],
        data=_json_safe(_field(chunk, "data")),
    )


def _message_type(message: Any) -> str:
    raw = _field(message, "type", _field(message, "role", ""))
    return str(raw).casefold()


def _tool_calls(message: Any) -> list[Any]:
    calls = _field(message, "tool_calls", None)
    if calls is None:
        additional = _field(message, "additional_kwargs", {})
        calls = _field(additional, "tool_calls", [])
    return list(calls or [])


def _call_arguments(call: Any) -> dict[str, Any]:
    arguments = _field(call, "args", _field(call, "arguments", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {"raw": arguments}
    if isinstance(arguments, Mapping):
        return _json_safe(arguments)
    return {"raw": _json_safe(arguments)}


def _tool_payload(content: Any) -> Any:
    if isinstance(content, str):
        try:
            return _json_safe(json.loads(content))
        except json.JSONDecodeError:
            return {"raw": content}
    return _json_safe(content)


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _state_messages(final_state: Any) -> list[Any]:
    values = _field(final_state, "values", {})
    messages = _field(values, "messages", [])
    return list(messages or [])


def extract_trace(
    events: Sequence[NormalizedEvent],
    final_state: Any,
    *,
    previous_state: Any | None = None,
) -> ObservedTrace:
    tool_calls: list[ObservedToolCall] = []
    tool_results: list[ObservedToolResult] = []
    validate_updates: list[dict[str, Any]] = []
    custom_steps: list[dict[str, Any]] = []
    errors: list[str] = []
    final_answer = ""

    for event in events:
        data = event.data
        if event.event_type == "updates" and isinstance(data, Mapping):
            validate = data.get("validate")
            if isinstance(validate, Mapping):
                validate_updates.append(dict(validate))
        if event.event_type == "custom" and isinstance(data, Mapping):
            step = data.get("data") if data.get("ns") == "step" else data
            if isinstance(step, Mapping) and isinstance(step.get("step"), str):
                custom_steps.append(dict(step))
        if event.event_type == "error":
            errors.append(json.dumps(data, sort_keys=True, default=str))

    all_messages = _state_messages(final_state)
    previous_messages = _state_messages(previous_state) if previous_state else []
    if previous_messages and all_messages[: len(previous_messages)] == previous_messages:
        messages = all_messages[len(previous_messages):]
    else:
        messages = all_messages

    calls_by_id: dict[str, str] = {}
    for message in all_messages:
        if _message_type(message) not in {"ai", "assistant"}:
            continue
        for call in _tool_calls(message):
            call_id = _field(call, "id", _field(call, "tool_call_id"))
            if call_id is not None:
                calls_by_id[str(call_id)] = str(_field(call, "name", ""))

    for message in messages:
        message_type = _message_type(message)
        calls = _tool_calls(message)
        if message_type in {"ai", "assistant"}:
            for call in calls:
                name = str(_field(call, "name", ""))
                call_id = _field(call, "id", _field(call, "tool_call_id"))
                arguments = _call_arguments(call)
                selected_model = arguments.get("model_id")
                observed = ObservedToolCall(
                    name=name,
                    arguments=arguments,
                    tool_call_id=str(call_id) if call_id is not None else None,
                    selected_model_id=(
                        str(selected_model) if selected_model is not None else None
                    ),
                )
                tool_calls.append(observed)
            if not calls:
                text = _text_content(_field(message, "content", ""))
                if text:
                    final_answer = text
        elif message_type == "tool":
            call_id = _field(message, "tool_call_id")
            name = str(_field(message, "name", ""))
            if not name and call_id is not None:
                name = calls_by_id.get(str(call_id), "")
            tool_results.append(
                ObservedToolResult(
                    name=name,
                    payload=_tool_payload(_field(message, "content")),
                    tool_call_id=str(call_id) if call_id is not None else None,
                )
            )

    return ObservedTrace(
        tool_calls=tool_calls,
        tool_results=tool_results,
        validate_updates=validate_updates,
        custom_steps=custom_steps,
        final_answer=final_answer,
        errors=errors,
        turns=[
            ObservedTurn(
                tool_calls=tool_calls,
                tool_results=tool_results,
                validate_updates=validate_updates,
                custom_steps=custom_steps,
                final_answer=final_answer,
                errors=errors,
            )
        ],
    )
