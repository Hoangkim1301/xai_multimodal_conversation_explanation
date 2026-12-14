"""Per-turn transcript model with two input adapters.

``CaseTurn``/``ToolCallRecord``/``CaseTranscript`` are the single internal turn
model used by both the live runner and the parity comparison:

- Adapter A (``build_transcript_from_state``) walks the *new* messages of one
  turn from LangGraph thread state (``threads.get_state``), mirroring
  ``evaluation/src/simxai_eval/events.py::extract_trace`` semantics per turn.
- Adapter B (``build_transcript_from_trace_events``) replays recorded canonical
  ``trace.jsonl`` events (``evaluation/src/simxai_eval/contracts.py::TraceEvent``
  kinds) into the same turns, mirroring ``events.py::load_observed_trace``.

The package never imports evaluation or backend code; the shapes below are the
read-only contracts those modules pin. Spec section 6: scoring takes only this
transcript, never agent-side traces.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ErrorKind = Literal["none", "guard_refusal", "tool_failure"]
EndedKind = Literal["ok", "step_limit", "timeout", "empty", "error"]

NOT_EXECUTED_STATUS = "not_executed"
"""Refusal marker the agent middleware writes into refused tool results
(``backend/src/agent/middleware.py::NOT_EXECUTED_STATUS``)."""

STEP_LIMIT_REPLY = (
    "I could not finish that request within the tool-step limit. "
    "Please narrow the question or ask about one thing at a time."
)
"""The agent's fixed reply when the per-turn model-call limit is exhausted;
mirrors ``backend/src/agent/middleware.py::STEP_LIMIT_REPLY``."""

STEP_LIMIT_MARKER = STEP_LIMIT_REPLY.split(". ")[0] + "."
"""First sentence of :data:`STEP_LIMIT_REPLY`; the stable marker for
step-limit turns. Pinned against the middleware constant by
``tests/test_transcript.py`` so drift in either file is caught."""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCallRecord(StrictModel):
    """One tool call with its verbatim arguments and its outcome.

    ``result`` holds the parsed JSON tool payload, or ``None`` when the call was
    refused or failed; ``error`` then carries the refusal or error payload.
    ``routed_model_id`` is the resolved model id string, or ``None`` when the
    record carries no model information.
    """

    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    routed_model_id: str | None = None
    result: Any | None = None
    error: dict[str, Any] | None = None
    error_kind: ErrorKind = "none"


class CaseTurn(StrictModel):
    """One user turn of a case: the calls it made, its answer and its ending."""

    user: str = ""
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    answer: str = ""
    ended: EndedKind = "ok"
    llm_name: str | None = None
    validate_updates: list[dict[str, Any]] = Field(default_factory=list)
    model_id_mismatch: bool = False
    duration_ms: float | None = None
    """Wall-clock duration the live runner records per turn; ``None`` for
    parity replays (the ``latency_ms`` score sums it, 0 when absent)."""
    tokens_total: int | None = None
    """Tokens used by the agent's own model calls in this turn (``usage_metadata`` of every AI
    message the turn produced); ``None`` when no message carried usage, as in old snapshots."""


class CaseTranscript(StrictModel):
    schema_version: int = 1
    prefill: list[dict[str, Any]] = Field(default_factory=list)
    """Messages seeded before the live turn (ours, never scored). Evaluators read ``turns``
    only; just ``self_correction`` and groundedness read this field."""
    turns: list[CaseTurn] = Field(default_factory=list)


def is_step_limit_reply(answer: str) -> bool:
    """Whether an answer is (or starts with) the fixed step-limit reply."""
    return answer.strip().startswith(STEP_LIMIT_MARKER)


def message_content_to_text(content: Any) -> str:
    """Visible text of a message content: strings kept, thinking blocks stripped."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and not _is_thinking_block(block):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _is_thinking_block(block: Mapping[str, Any]) -> bool:
    kind = block.get("type")
    if isinstance(kind, str) and kind.casefold() in {"thinking", "reasoning"}:
        return True
    return "thinking" in block or "reasoning" in block


def _field(value: Any, name: str, default: Any = None) -> Any:
    """Read ``name`` from a mapping or an object; mirrors events.py helpers."""
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _kind(event: Any) -> Any:
    return _field(event, "kind")


def _payload(event: Any) -> Any:
    return _field(event, "payload")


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
    """Verbatim arguments of a tool call; mirrors events.py ``_call_arguments``."""
    arguments = _field(call, "args", _field(call, "arguments", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {"raw": arguments}
    if isinstance(arguments, Mapping):
        return dict(arguments)
    return {"raw": arguments}


def _tool_payload(content: Any) -> Any:
    """Parsed JSON tool-result content; mirrors events.py ``_tool_payload``."""
    if isinstance(content, str):
        try:
            return json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return {"raw": content}
    return content


def _is_refusal(payload: Any) -> bool:
    return isinstance(payload, Mapping) and payload.get("status") == NOT_EXECUTED_STATUS


def _has_error(payload: Any) -> bool:
    return isinstance(payload, Mapping) and bool(payload.get("error"))


def _model_used_id(payload: Any) -> str | None:
    if not isinstance(payload, Mapping):
        return None
    model_used = payload.get("model_used")
    if not isinstance(model_used, Mapping):
        return None
    model_id = model_used.get("model_id")
    return str(model_id) if model_id is not None else None


# ---------------------------------------------------------------------------
# Adapter A: live thread state
# ---------------------------------------------------------------------------


def _diff_messages(before: list[Any], after: list[Any]) -> list[Any]:
    """Messages produced since the previous state; mirrors extract_trace."""
    if before and after[: len(before)] == before:
        return after[len(before) :]
    return list(after)


def _turn_user_text(user_texts: Any, new: list[Any]) -> str:
    if isinstance(user_texts, str):
        return user_texts
    if (
        isinstance(user_texts, Sequence)
        and not isinstance(user_texts, (str, bytes, bytearray))
        and user_texts
    ):
        return str(user_texts[-1])
    for message in new:
        if _message_type(message) in {"human", "user"}:
            return message_content_to_text(_field(message, "content", ""))
    return ""


def _register_ai_calls(turn: CaseTurn, message: Any) -> dict[str, ToolCallRecord]:
    """Append one record per tool call of an AI message; return them by id."""
    registered: dict[str, ToolCallRecord] = {}
    for call in _tool_calls(message):
        call_id = _field(call, "id", _field(call, "tool_call_id"))
        record = ToolCallRecord(name=str(_field(call, "name", "")), args=_call_arguments(call))
        turn.tool_calls.append(record)
        if call_id is not None:
            registered[str(call_id)] = record
    return registered


def _consume_result(turn: CaseTurn, record: ToolCallRecord, content: Any) -> None:
    payload = _tool_payload(content)
    if _is_refusal(payload):
        record.error_kind = "guard_refusal"
        record.result = None
        record.error = dict(payload)
        turn.validate_updates.append(dict(payload))
        # The tool never ran: fall back to the LLM's own model choice so
        # the refused call still shows which model the agent asked for.
        chosen = record.args.get("model_id")
        record.routed_model_id = str(chosen) if chosen is not None else None
        return
    if _has_error(payload):
        record.error_kind = "tool_failure"
        record.result = None
        record.error = dict(payload)
        return
    record.result = payload
    routed = _model_used_id(payload)
    if routed is not None:
        record.routed_model_id = routed
        chosen = record.args.get("model_id")
        if chosen is not None and str(chosen) != routed:
            # Both sources are available and disagree: flag the turn instead of
            # silently picking one (plan review focus 3).
            turn.model_id_mismatch = True


def _consume_tool_message(
    turn: CaseTurn,
    message: Any,
    by_call_id: dict[str, ToolCallRecord],
) -> None:
    call_id = _field(message, "tool_call_id")
    record = by_call_id.get(str(call_id)) if call_id is not None else None
    if record is None:
        record = ToolCallRecord(name=str(_field(message, "name", "")), args={})
        turn.tool_calls.append(record)
    _consume_result(turn, record, _field(message, "content"))


def _message_tokens(message: Any) -> int | None:
    """``total_tokens`` of one AI message's ``usage_metadata``, or ``None`` without usage."""
    usage = _field(message, "usage_metadata")
    if not isinstance(usage, Mapping):
        return None
    total = usage.get("total_tokens")
    if isinstance(total, int) and not isinstance(total, bool):
        return total
    parts = [usage.get("input_tokens"), usage.get("output_tokens")]
    ints = [p for p in parts if isinstance(p, int) and not isinstance(p, bool)]
    return sum(ints) if ints else None


def _fill_turn_from_state_messages(turn: CaseTurn, new: list[Any]) -> None:
    """Populate one turn from the messages produced during it."""
    by_call_id: dict[str, ToolCallRecord] = {}
    answer_message: Any = None
    token_counts: list[int] = []
    for message in new:
        message_type = _message_type(message)
        if message_type in {"ai", "assistant"}:
            tokens = _message_tokens(message)
            if tokens is not None:
                token_counts.append(tokens)
            by_call_id.update(_register_ai_calls(turn, message))
            if not _tool_calls(message):
                answer_message = message
        elif message_type == "tool":
            _consume_tool_message(turn, message, by_call_id)
    if answer_message is not None:
        turn.answer = message_content_to_text(_field(answer_message, "content", ""))
        metadata = _field(answer_message, "additional_kwargs", {})
        metadata = metadata.get("metadata", {}) if isinstance(metadata, Mapping) else {}
        llm_name = metadata.get("llm_name") if isinstance(metadata, Mapping) else None
        turn.llm_name = str(llm_name) if llm_name is not None else None
    if token_counts:
        turn.tokens_total = sum(token_counts)


def _turn_ending(turn: CaseTurn, new: list[Any], timed_out: bool) -> EndedKind:
    if timed_out:
        return "timeout"
    if not new or not turn.answer.strip():
        return "empty"
    if is_step_limit_reply(turn.answer):
        return "step_limit"
    return "ok"


def build_transcript_from_state(
    messages_before: Sequence[Any],
    messages_after: Sequence[Any],
    user_texts: str | Sequence[str],
    *,
    timed_out: bool = False,
) -> CaseTranscript:
    """Build the transcript of one turn from the live thread state diff.

    ``messages_before`` is the thread state before the turn's run and
    ``messages_after`` the state after; ``user_texts`` supplies the user prompt
    (a sequence uses its last item, mirroring one call per turn). The runner
    sets ``timed_out`` when the turn's wait-for raised.
    """
    new = _diff_messages(list(messages_before or []), list(messages_after or []))
    turn = CaseTurn(user=_turn_user_text(user_texts, new))
    _fill_turn_from_state_messages(turn, new)
    turn.ended = _turn_ending(turn, new, timed_out)
    return CaseTranscript(turns=[turn])


# ---------------------------------------------------------------------------
# Adapter B: recorded trace events
# ---------------------------------------------------------------------------


def _user_text_from_payload(payload: Any) -> str:
    if isinstance(payload, Mapping):
        text = payload.get("text")
        return str(text) if text is not None else ""
    return str(payload) if payload is not None else ""


def _arguments_from_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        return {}
    arguments = payload.get("arguments")
    if isinstance(arguments, Mapping):
        return dict(arguments)
    if isinstance(arguments, str):
        try:
            decoded = json.loads(arguments)
        except json.JSONDecodeError:
            return {"raw": arguments}
        return dict(decoded) if isinstance(decoded, Mapping) else {"raw": decoded}
    if arguments is None:
        return {}
    return {"raw": arguments}


def _unmatched_take(unmatched: list[ToolCallRecord]) -> ToolCallRecord | None:
    if not unmatched:
        return None
    return unmatched.pop()


def _flush(current: CaseTurn | None, turns: list[CaseTurn]) -> None:
    if current is not None:
        turns.append(current)


def build_transcript_from_trace_events(events: Sequence[Any]) -> CaseTranscript:
    """Replay recorded canonical trace events into the same per-turn transcript.

    Handles every recorded event kind: ``user_message``, ``tool_call``,
    ``tool_result``, ``assistant_message``, ``error``, ``turn_complete`` and
    ``agent_step`` (validate-type updates feed ``validate_updates``). Refusals
    appear either as ``tool_result`` payloads with ``status`` ``not_executed``
    or as ``error`` events carrying that payload; uncaught tool crashes appear
    as a ``tool_call`` without a matching ``tool_result`` followed by an error
    whose message is a JSON-encoded object.
    """
    turns: list[CaseTurn] = []
    current: CaseTurn | None = None
    by_call_id: dict[str, ToolCallRecord] = {}
    unmatched: list[ToolCallRecord] = []

    def ensure_turn() -> CaseTurn:
        nonlocal current
        if current is None:
            current = CaseTurn(user="")
        return current

    for event in events:
        kind = _kind(event)
        payload = _payload(event)

        if kind == "user_message":
            _flush(current, turns)
            current = CaseTurn(user=_user_text_from_payload(payload))
            by_call_id = {}
            unmatched = []
        elif kind == "tool_call":
            turn = ensure_turn()
            arguments = _arguments_from_payload(payload)
            routed = arguments.get("model_id")
            if routed is None and isinstance(payload, Mapping):
                selected = payload.get("selected_model_id")
                routed = str(selected) if selected is not None else None
            record = ToolCallRecord(
                name=str(payload.get("name", "")) if isinstance(payload, Mapping) else "",
                args=arguments,
                routed_model_id=str(routed) if routed is not None else None,
            )
            turn.tool_calls.append(record)
            call_id = payload.get("tool_call_id") if isinstance(payload, Mapping) else None
            if call_id is not None:
                by_call_id[str(call_id)] = record
            unmatched.append(record)
        elif kind == "tool_result":
            turn = ensure_turn()
            inner = payload.get("payload") if isinstance(payload, Mapping) else payload
            call_id = payload.get("tool_call_id") if isinstance(payload, Mapping) else None
            record = by_call_id.get(str(call_id)) if call_id is not None else None
            if record is None:
                name = payload.get("name", "") if isinstance(payload, Mapping) else ""
                record = ToolCallRecord(name=str(name), args={})
                turn.tool_calls.append(record)
            else:
                if record in unmatched:
                    unmatched.remove(record)
            if _is_refusal(inner):
                record.error_kind = "guard_refusal"
                record.result = None
                record.error = dict(inner)
                turn.validate_updates.append(dict(inner))
            elif _has_error(inner):
                record.error_kind = "tool_failure"
                record.result = None
                record.error = dict(inner)
            else:
                record.result = inner
                ran = _model_used_id(inner)
                mismatch = (
                    ran is not None
                    and record.routed_model_id is not None
                    and record.routed_model_id != ran
                )
                if mismatch:
                    turn.model_id_mismatch = True
        elif kind == "agent_step":
            if isinstance(payload, Mapping) and payload.get("type") == "validate":
                data = payload.get("data")
                if isinstance(data, Mapping):
                    ensure_turn().validate_updates.append(dict(data))
        elif kind == "assistant_message":
            content = payload.get("content", "") if isinstance(payload, Mapping) else payload
            ensure_turn().answer = message_content_to_text(content)
        elif kind == "error":
            turn = ensure_turn()
            message = payload.get("message") if isinstance(payload, Mapping) else payload
            decoded: Any = message
            if isinstance(message, str):
                try:
                    decoded = json.loads(message)
                except (json.JSONDecodeError, ValueError):
                    decoded = message
            if isinstance(decoded, Mapping) and decoded.get("status") == NOT_EXECUTED_STATUS:
                record = _unmatched_take(unmatched)
                if record is not None:
                    record.error_kind = "guard_refusal"
                    record.result = None
                    record.error = dict(decoded)
                turn.validate_updates.append(dict(decoded))
            elif isinstance(decoded, Mapping) and "error" in decoded:
                record = _unmatched_take(unmatched)
                if record is not None:
                    record.error_kind = "tool_failure"
                    record.result = None
                    record.error = dict(decoded)
                else:
                    turn.ended = "error"
            # Plain-text errors (budget breaches, connection errors) surface
            # through the recorded turn_complete status below.
        elif kind == "turn_complete":
            if current is not None:
                status = payload.get("status") if isinstance(payload, Mapping) else None
                if status == "error":
                    current.ended = "error"
                _flush(current, turns)
                current = None
                by_call_id = {}
                unmatched = []
    _flush(current, turns)
    return CaseTranscript(turns=turns)
