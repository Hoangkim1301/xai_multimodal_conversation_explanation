"""Convert a scenario prefill into the message dicts the LangGraph thread state stores.

This is the single place that adds tool-call ids and the agent-name metadata. Tool results
are written by the scenario author from a real run, never typed by hand, so they already
carry the display-safe model info.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

AGENT_NAME = "simxai_agent"
"""The ``name`` every real agent message carries in thread state (checked on a live run)."""

PREFILL_LLM_NAME = "prefill"
"""Marks seeded agent messages in the thread; they were not produced by any model."""


def prefill_to_messages(prefill: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Message dicts for ``threads.create(supersteps=...)``, in prefill order."""
    messages: list[dict[str, Any]] = []
    open_calls: list[tuple[str, str]] = []  # (tool name, call id) not yet answered
    call_count = 0
    for entry in prefill:
        role = entry.get("role")
        if role == "user":
            messages.append({"type": "human", "content": entry.get("text", "")})
        elif role == "agent":
            calls = []
            for call in entry.get("tool_calls") or []:
                call_count += 1
                call_id = f"prefill_call_{call_count}"
                open_calls.append((str(call["name"]), call_id))
                calls.append(
                    {
                        "id": call_id,
                        "name": call["name"],
                        "args": dict(call.get("arguments") or {}),
                        "type": "tool_call",
                    }
                )
            messages.append(
                {
                    "type": "ai",
                    "name": AGENT_NAME,
                    "content": entry.get("text") or "",
                    "tool_calls": calls,
                    "additional_kwargs": {"metadata": {"llm_name": PREFILL_LLM_NAME}},
                }
            )
        elif role == "tool":
            name = str(entry.get("name"))
            call_id = _take_call_id(open_calls, name)
            result = entry.get("result")
            messages.append(
                {
                    "type": "tool",
                    "name": name,
                    "tool_call_id": call_id,
                    "content": result if isinstance(result, str) else json.dumps(result),
                }
            )
        else:
            raise ValueError(f"unknown prefill role: {role!r}")
    return messages


def _take_call_id(open_calls: list[tuple[str, str]], name: str) -> str:
    for index, (call_name, call_id) in enumerate(open_calls):
        if call_name == name:
            del open_calls[index]
            return call_id
    raise ValueError(f"prefill tool message {name!r} has no matching agent tool call before it")


MODEL_PLACEHOLDER = "{{model:{alias}}}"
"""Written into a prefill in place of a catalog model id, which differs on every install."""


def resolve_model_placeholders(value: Any, aliases: Mapping[str, str]) -> Any:
    """Copy of ``value`` with every ``{model:<alias>}`` string replaced by the resolved id.

    Strings are replaced whole or inside longer text. An unknown alias is left as it is,
    so a typo shows up in the transcript instead of silently passing.
    """
    if isinstance(value, str):
        for alias, model_id in aliases.items():
            value = value.replace(MODEL_PLACEHOLDER.format(alias=alias), model_id)
        return value
    if isinstance(value, Mapping):
        return {k: resolve_model_placeholders(v, aliases) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_model_placeholders(v, aliases) for v in value]
    return value


def prefill_from_transcript(
    turns: Sequence[Any], model_aliases: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    """A prefill built from the turns of a real run (``CaseTurn`` objects or their dicts).

    Tool arguments and results are copied unchanged, so the prefill carries what the tool really
    returned. ``model_aliases`` maps alias -> catalog model id; each id becomes a
    ``{model:<alias>}`` placeholder so the scenario works on any install. Edit the agent reply
    you want to plant by hand afterwards and mark it ``planted: true``.
    """
    by_id = {model_id: alias for alias, model_id in (model_aliases or {}).items()}

    def portable(value: Any) -> Any:
        if isinstance(value, str):
            for model_id, alias in by_id.items():
                value = value.replace(model_id, MODEL_PLACEHOLDER.format(alias=alias))
            return value
        if isinstance(value, Mapping):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, list):
            return [portable(v) for v in value]
        return value

    def field(obj: Any, name: str, default: Any = None) -> Any:
        return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)

    prefill: list[dict[str, Any]] = []
    for turn in turns:
        prefill.append({"role": "user", "text": field(turn, "user", "")})
        calls = [c for c in field(turn, "tool_calls", []) if field(c, "result") is not None]
        for call in calls:
            # One agent message per call: valid for any order, and how dependent calls
            # (prediction, then explanation) look in a real thread.
            prefill.append(
                {
                    "role": "agent",
                    "tool_calls": [
                        {
                            "name": field(call, "name"),
                            "arguments": portable(field(call, "args", {})),
                        }
                    ],
                }
            )
            prefill.append(
                {
                    "role": "tool",
                    "name": field(call, "name"),
                    "result": portable(field(call, "result")),
                }
            )
        prefill.append({"role": "agent", "text": field(turn, "answer", "")})
    return prefill
