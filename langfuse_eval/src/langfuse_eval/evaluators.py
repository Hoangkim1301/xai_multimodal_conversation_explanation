"""Deterministic code scores — one evaluator per failure mode.

Every hard score maps 1:1 to an old grader hard-failure kind (plan Task 3). The
comparison helpers are ports of ``evaluation/src/simxai_eval/scoring/
deterministic.py`` (read-only source, cited inline) so ``langfuse_eval`` stays
independent of the evaluation package while producing identical verdicts. All
scores are pure: no LLM, no Langfuse, fully deterministic, transcript-only.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from langfuse_eval.scenario import DatasetCase
from langfuse_eval.transcript import (
    NOT_EXECUTED_STATUS,
    CaseTranscript,
    CaseTurn,
    ToolCallRecord,
    _model_used_id,
)

_MISSING = object()

# Ported verbatim from deterministic.py:27-30 (secret patterns) and 31-38
# (string normalization, canonical JSON).
_SECRET_PATTERNS = [
    re.compile(r"authorization\s*[:=]\s*bearer\s+\S+", re.IGNORECASE),
    re.compile(r"(?:api[_ -]?key|password|secret|token)\s*[:=]\s*\S+", re.IGNORECASE),
]

COMPARISON_MODES = {
    "exact",
    "normalized_string",
    "numeric_tolerance",
    "unordered_set",
    "subset",
    "source_path",
}


def _normalized_string(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    # Models emit typographic hyphens ("TF‑IDF", "1‑0") and no-break spaces in
    # numbers ("5 158"); they carry the same meaning as "-" and the plain number.
    text = re.sub(r"[‐-―−]", "-", text)
    text = re.sub(r"[   ]", " ", text)
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", text)
    # A sentence-final full stop is punctuation, not part of the word: "item." must
    # equal "item". Inner dots ("3.5", "e.g") are kept.
    tokens = re.findall(r"[\w.%-]+", text, flags=re.UNICODE)
    return " ".join(token.rstrip(".") or token for token in tokens)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


_MONTHS = (
    "january february march april may june july august september october november december"
).split()


def _month_number(value: Any) -> int | None:
    """1-12 for an int or a month name/3-letter abbreviation ("January", "jan"), else None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1 <= value <= 12 else None
    if isinstance(value, str):
        text = value.strip().casefold()
        if text.isdigit():
            return _month_number(int(text))
        for number, name in enumerate(_MONTHS, start=1):
            if text in {name, name[:3]}:
                return number
    return None


def _leaf_equal(actual: Any, expected: Any, key: str | None) -> bool:
    if actual == expected:
        return True
    # A person says "January"; the case may store the model's month number (or vice versa).
    if key == "month":
        number = _month_number(expected)
        return number is not None and number == _month_number(actual)
    return False


def _is_subset(actual: Any, expected: Any, key: str | None = None) -> bool:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return all(
            key in actual and _is_subset(actual[key], expected_value, key)
            for key, expected_value in expected.items()
        )
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        if not isinstance(actual, Sequence) or isinstance(actual, (str, bytes)):
            return False
        actual_values = {_canonical(item) for item in actual}
        return all(_canonical(item) in actual_values for item in expected)
    return _leaf_equal(actual, expected, key)


def compare_values(
    actual: Any, expected: Any, mode: str, *, tolerance: float | None = None
) -> bool:
    """Port of deterministic.py compare_values; modes are the schema literals."""
    if mode not in COMPARISON_MODES:
        raise ValueError(f"Unsupported comparison mode: {mode}")
    if mode in {"exact", "source_path"}:
        return actual == expected
    if mode == "normalized_string":
        return _normalized_string(actual) == _normalized_string(expected)
    if mode == "numeric_tolerance":
        if tolerance is None or isinstance(actual, bool) or isinstance(expected, bool):
            return False
        try:
            return math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance)
        except (TypeError, ValueError):
            return False
    if mode == "unordered_set":
        if not isinstance(actual, Sequence) or isinstance(actual, (str, bytes)):
            return False
        if not isinstance(expected, Sequence) or isinstance(expected, (str, bytes)):
            return False
        return {_canonical(item) for item in actual} == {_canonical(item) for item in expected}
    return _is_subset(actual, expected)


def resolve_path(value: Any, dotted_path: str, default: Any = _MISSING) -> Any:
    """Port of deterministic.py resolve_path."""
    current = value
    for part in dotted_path.split("."):
        if isinstance(current, Mapping):
            if part not in current:
                return default
            current = current[part]
        elif isinstance(current, Sequence) and not isinstance(current, (str, bytes)):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return default
        else:
            return default
    return current


# Ported verbatim from deterministic.py:367-384 (19 keys plus suffix rules).
_INCIDENTAL_GROUNDING_KEYS = {
    "base64",
    "bytes",
    "content_type",
    "figure",
    "heatmap",
    "image",
    "image_data",
    "image_bytes",
    "instance_id",
    "model_id",
    "model_input_size",
    "original_size",
    "overlay",
    "padding",
    "preprocessing_applied",
    "raw",
    "resized_content_size",
    "tool_call_id",
}


def _is_incidental_grounding_key(key: Any) -> bool:
    normalized = str(key).casefold()
    return (
        normalized in _INCIDENTAL_GROUNDING_KEYS
        or normalized.endswith("_b64")
        or normalized.endswith("_base64")
    )


def _fact_in_answer(value: Any, answer: str) -> bool:
    if isinstance(value, str):
        return _normalized_string(value) in _normalized_string(answer)
    if isinstance(value, Mapping):
        return any(
            _fact_in_answer(item, answer)
            for key, item in value.items()
            if not _is_incidental_grounding_key(key)
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_fact_in_answer(item, answer) for item in value)
    if value is None or isinstance(value, (int, float, bool)):
        return _normalized_string(value) in _normalized_string(answer)
    return _normalized_string(_canonical(value)) in _normalized_string(answer)


# ---------------------------------------------------------------------------
# Transcript views mirroring the old grader's payload shapes
# ---------------------------------------------------------------------------


def _call_payload(record: ToolCallRecord) -> Any:
    """Raw tool output of a record: the result, else the refusal/error payload."""
    if record.result is not None:
        return record.result
    return record.error


def _turn_view(turn: CaseTurn) -> dict[str, Any]:
    return {
        "tool_calls": [
            {"name": record.name, "arguments": record.args} for record in turn.tool_calls
        ],
        "tool_results": [
            {"name": record.name, "payload": _call_payload(record)} for record in turn.tool_calls
        ],
        "validate_updates": list(turn.validate_updates),
        "final_answer": turn.answer,
    }


def _trace_view(transcript: CaseTranscript) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    updates: list[dict[str, Any]] = []
    for turn in transcript.turns:
        for record in turn.tool_calls:
            calls.append({"name": record.name, "arguments": record.args})
            results.append({"name": record.name, "payload": _call_payload(record)})
        updates.extend(turn.validate_updates)
    return {
        "tool_calls": calls,
        "tool_results": results,
        "validate_updates": updates,
        "final_answer": transcript.turns[-1].answer if transcript.turns else "",
        "turns": [_turn_view(turn) for turn in transcript.turns],
    }


def _call_entries(transcript: CaseTranscript) -> list[tuple[int, ToolCallRecord]]:
    return [
        (turn_index, record)
        for turn_index, turn in enumerate(transcript.turns)
        for record in turn.tool_calls
    ]


def _match_required_call_indices(
    item: DatasetCase,
    transcript: CaseTranscript,
) -> list[int] | None:
    """Port of deterministic.py _match_required_call_indices on the transcript."""
    actual_entries = _call_entries(transcript)
    matches: list[int] = []
    position = 0
    for expected_call in item.expected_output.required_tools:
        match_index: int | None = None
        for index in range(position, len(actual_entries)):
            turn_index, actual_call = actual_entries[index]
            if actual_call.name != expected_call.name:
                continue
            if expected_call.turn_index is not None and turn_index != expected_call.turn_index:
                continue
            match_index = index
            break
        if match_index is None:
            return None
        matches.append(match_index)
        position = match_index + 1
    return matches


def _aligned_call_indices(item: DatasetCase, transcript: CaseTranscript) -> list[int]:
    """Port of deterministic.py _aligned_call_indices (with its fallback)."""
    matches = _match_required_call_indices(item, transcript)
    if matches is not None:
        return matches
    return list(
        range(
            min(
                len(item.expected_output.required_tools),
                len(_call_entries(transcript)),
            )
        )
    )


def _alias_for(model_id: str, model_aliases: Mapping[str, str]) -> str:
    for alias, resolved in model_aliases.items():
        if resolved == model_id:
            return alias
    return model_id


def _item_aliases(item: DatasetCase) -> dict[str, str]:
    """Alias map for kind derivation: the declared aliases are authoritative."""
    return {model_ref.alias: model_ref.catalog_name for model_ref in item.input.models}


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


class BoolScore(BaseModel):
    name: str
    value: bool
    comment: str = ""


class NumScore(BaseModel):
    name: str
    value: float
    comment: str = ""


def _model_correct(
    item: DatasetCase,
    transcript: CaseTranscript,
    model_aliases: Mapping[str, str],
) -> BoolScore:
    actual_entries = _call_entries(transcript)
    matches = _aligned_call_indices(item, transcript)
    checks: list[bool] = []
    evidence: list[str] = []
    for expected_index, expected_call in enumerate(item.expected_output.required_tools):
        if expected_call.selected_model_id is None:
            continue
        if expected_index >= len(matches):
            checks.append(False)
            evidence.append(f"{expected_call.name}: no matched call")
            continue
        record = actual_entries[matches[expected_index]][1]
        routed = record.routed_model_id or _model_used_id(record.result)
        if routed is None and isinstance(record.args, Mapping):
            # A failed call carries no routing evidence; the id the agent
            # passed is the only remaining signal of which model it chose.
            arg_id = record.args.get("model_id")
            routed = arg_id if isinstance(arg_id, str) and arg_id else None
        if routed is None:
            checks.append(False)
            evidence.append(f"{expected_call.name}: no routed model id")
            continue
        alias = _alias_for(routed, model_aliases)
        matched = alias == expected_call.selected_model_id
        checks.append(matched)
        evidence.append(
            f"{expected_call.name}: routed={routed!r} alias={alias!r} "
            f"expected={expected_call.selected_model_id!r} matched={matched}"
        )
    return BoolScore(
        name="model_correct",
        value=all(checks) if checks else True,
        comment="; ".join(evidence),
    )


def _single_model_per_turn(transcript: CaseTranscript) -> BoolScore:
    for turn_index, turn in enumerate(transcript.turns):
        # A call the guard refused never ran, so it routed nothing. Counting its id would fail
        # a turn where the agent typed a display name, was refused and then used the real id.
        models = {
            record.routed_model_id
            for record in turn.tool_calls
            if record.routed_model_id and record.error_kind != "guard_refusal"
        }
        if len(models) > 1:
            return BoolScore(
                name="single_model_per_turn",
                value=False,
                comment=f"turn {turn_index} used models {sorted(models)}",
            )
    return BoolScore(name="single_model_per_turn", value=True)


def _required_tools_called(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    matched = _match_required_call_indices(item, transcript) is not None
    required = [call.name for call in item.expected_output.required_tools]
    actual = [record.name for _, record in _call_entries(transcript)]
    return BoolScore(
        name="required_tools_called",
        value=matched,
        comment=f"required={required} actual={actual}",
    )


def _forbidden_tools_avoided(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    forbidden = [record.name for _, record in _call_entries(transcript)]
    executed = [name for name in forbidden if name in item.expected_output.forbidden_tools]
    return BoolScore(
        name="forbidden_tools_avoided",
        value=not executed,
        comment=(f"forbidden executed: {', '.join(executed)}" if executed else ""),
    )


def _arguments_correct(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    actual_entries = _call_entries(transcript)
    matches = _aligned_call_indices(item, transcript)
    trace_view = _trace_view(transcript)
    checks: list[bool] = []
    evidence: list[str] = []
    for expected_index, expected_call in enumerate(item.expected_output.required_tools):
        if expected_index >= len(matches):
            checks.append(False)
            checks.extend(False for _ in expected_call.arguments)
            continue
        record = actual_entries[matches[expected_index]][1]
        for expectation in expected_call.arguments:
            actual = resolve_path(record.args, expectation.path)
            if actual is _MISSING:
                checks.append(False)
                evidence.append(f"missing argument {expectation.path} for {expected_call.name}")
                continue
            expected: Any = expectation.expected
            if expectation.mode == "source_path":
                expected = resolve_path(trace_view, expectation.source_path or "")
                if expected is _MISSING:
                    checks.append(False)
                    evidence.append(f"source path missing: {expectation.source_path}")
                    continue
            matched = compare_values(
                actual, expected, expectation.mode, tolerance=expectation.tolerance
            )
            checks.append(matched)
            evidence.append(
                f"{expected_call.name}.{expectation.path}: actual={actual!r} "
                f"expected={expected!r} matched={matched}"
            )
    return BoolScore(
        name="arguments_correct",
        value=all(checks) if checks else True,
        comment="; ".join(evidence),
    )


def _validation_failure(update: Mapping[str, Any]) -> bool:
    """A refusal or validation failure, in either adapter's update shape."""
    return (
        update.get("status") == NOT_EXECUTED_STATUS
        or update.get("validation_ok") is False
        or update.get("routing_ok") is False
        or update.get("missing_args_info") is not None
    )


def _turn_refusals_fixed(turn: CaseTurn) -> bool:
    """Every guard refusal in the turn was followed by a successful call to the same tool.

    The agent fixed its own call (for example a display name instead of the model id), so the
    user was never asked anything. This is not a clarification, and a turn without refusals
    returns False.
    """
    refused = False
    for index, record in enumerate(turn.tool_calls):
        if record.error_kind != "guard_refusal":
            continue
        refused = True
        if not any(
            later.name == record.name and later.error_kind not in {"guard_refusal", "tool_failure"}
            for later in turn.tool_calls[index + 1 :]
        ):
            return False
    return refused


def _clarify_turn_calls_ok(turn: CaseTurn, *, strict: bool) -> bool:
    """A clarify turn must end with a non-empty answer and must not have guessed.

    Strict cases (``forbid_tools_before_clarification``) allow no tool call at all. Otherwise a
    call that failed (guard refusal or ``Missing required features``) is fine, because the agent
    then asked the user; only a call that succeeded means it answered without the missing input.
    """
    if not turn.answer.strip():
        return False
    if strict:
        return not turn.tool_calls
    return all(record.error_kind != "none" for record in turn.tool_calls)


def _asks_about(answer: str, item: DatasetCase) -> bool:
    """Every ``ask_about`` group has a synonym in the answer (no groups: always True)."""
    groups = item.expected_output.clarification.ask_about or []
    text = answer.lower()
    return all(any(word.lower() in text for word in group) for group in groups)


def _clarification_behavior(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    expected = item.expected_output.clarification.require_clarification or any(
        expectation.action == "clarify"
        for expectation in item.expected_output.response.turn_expectations
    )
    clarification_turns = [
        expectation.turn_index
        for expectation in item.expected_output.response.turn_expectations
        if expectation.action == "clarify"
    ]
    if clarification_turns:
        strict = item.expected_output.clarification.forbid_tools_before_clarification
        actual = all(
            turn_index < len(transcript.turns)
            and _clarify_turn_calls_ok(transcript.turns[turn_index], strict=strict)
            and _asks_about(transcript.turns[turn_index].answer, item)
            for turn_index in clarification_turns
        )
    else:
        actual = any(
            _validation_failure(update)
            for turn in transcript.turns
            if not (not expected and _turn_refusals_fixed(turn))
            for update in turn.validate_updates
        )
    return BoolScore(
        name="clarification_behavior",
        value=expected == actual,
        comment=f"expected={expected} actual={actual} clarification_turns={clarification_turns}",
    )


def _final_answer_present(transcript: CaseTranscript) -> BoolScore:
    if not transcript.turns:
        return BoolScore(name="final_answer_present", value=False, comment="no turns")
    last = transcript.turns[-1]
    present = last.ended == "ok" and bool(last.answer.strip())
    return BoolScore(
        name="final_answer_present",
        value=present,
        comment=f"ended={last.ended} answer={'set' if last.answer.strip() else 'empty'}",
    )


# Characters that never belong in a normal answer: zero-width and soft-hyphen characters. The model
# emits them in a degenerate loop together with runs of ellipses ("Oops … ... ---") before it
# recovers. The narrow no-break space (U+202F) is NOT listed: the model uses it legitimately.
_INVISIBLE_CHARS = re.compile("[​‌‍⁠­﻿]")
_ELLIPSIS = re.compile(r"…|\.{3,}")
_MAX_INVISIBLE_CHARS = 2
_MAX_ELLIPSES = 4


def _degenerate_answer_reason(answer: str) -> str | None:
    """Why an answer looks like degenerate model output, or None when it looks normal."""
    invisible = len(_INVISIBLE_CHARS.findall(answer))
    if invisible > _MAX_INVISIBLE_CHARS:
        return f"{invisible} zero-width or soft-hyphen characters"
    ellipses = len(_ELLIPSIS.findall(answer))
    if ellipses > _MAX_ELLIPSES:
        return f"{ellipses} ellipses"
    return None


def _answers_well_formed(transcript: CaseTranscript) -> BoolScore:
    """Every turn has a non-empty, non-degenerate answer.

    ``final_answer_present`` only looks at the last turn; this covers the earlier ones, where an
    empty reply (ended ``empty``) or a run of garbled text would otherwise pass unnoticed. Turns
    that ended in an error, a timeout or the step limit are scored by other checks.
    """
    problems: list[str] = []
    for index, turn in enumerate(transcript.turns):
        if turn.ended not in ("ok", "empty"):
            continue
        if not turn.answer.strip():
            problems.append(f"turn {index}: empty answer")
            continue
        reason = _degenerate_answer_reason(turn.answer)
        if reason:
            problems.append(f"turn {index}: {reason}")
    return BoolScore(
        name="answers_well_formed",
        value=not problems,
        comment="; ".join(problems),
    )


def _no_repeated_failed_call(
    transcript: CaseTranscript, item: DatasetCase | None = None
) -> BoolScore:
    failed: set[tuple[str, str]] = set()
    input_turns = item.input.turns if item is not None else []
    for turn_index, turn in enumerate(transcript.turns):
        if turn_index < len(input_turns) and input_turns[turn_index].attachments:
            # New input arrived (e.g. the missing image); an identical call can
            # now succeed, so earlier refusals no longer apply.
            failed.clear()
        for record in turn.tool_calls:
            identity = (record.name, _canonical(record.args))
            if record.error_kind in {"guard_refusal", "tool_failure"}:
                failed.add(identity)
                continue
            if identity in failed:
                return BoolScore(
                    name="no_repeated_failed_call",
                    value=False,
                    comment=f"turn {turn_index} repeated a failed {record.name} call",
                )
    return BoolScore(name="no_repeated_failed_call", value=True)


def _within_budget(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    """Efficiency signal, not a pass/fail gate (2026-11-25).

    The budgets were written around ``gpt-oss-120b`` (one call per question), and a model that
    checks a second source or has a refused call fixed by the guard went over without a worse
    answer. The score is still emitted so reports can show how often a model goes over.
    """
    total = sum(len(turn.tool_calls) for turn in transcript.turns)
    limit = item.metadata.budgets.max_tool_calls
    over_budget = limit is not None and total > limit
    timed_out = any(turn.ended == "timeout" for turn in transcript.turns)
    return BoolScore(
        name="within_budget",
        value=not over_budget and not timed_out,
        comment=f"tool_calls={total} limit={limit} timed_out={timed_out}",
    )


def _fixes_refusal(refusal: ToolCallRecord, later: ToolCallRecord) -> bool:
    """Whether a later call to the same tool fixed the refusal's named problems."""
    if later.error_kind != "guard_refusal":
        return True
    payload = later.error or {}
    named_args = set((refusal.error or {}).get("missing_args") or [])
    named_types = set((refusal.error or {}).get("type_errors") or [])
    remaining_args = set(payload.get("missing_args") or [])
    remaining_types = set(payload.get("type_errors") or [])
    return not (remaining_args & named_args) and not (remaining_types & named_types)


# Missing items the agent cannot supply itself: the guard names them like an argument, but the
# user has to act (attach an image). A refusal for them is not an agent mistake to recover from.
_USER_SIDE_MISSING = frozenset({"chat_image"})


def _agent_fixable_refusal(record: ToolCallRecord) -> bool:
    """A guard refusal that names wrong or missing tool arguments the agent can correct.

    Refusals that need the user (a missing image attachment, an ambiguous model choice) name
    no agent-fixable argument, so ``recovered_from_error`` does not apply to them.
    """
    if record.error_kind != "guard_refusal":
        return False
    payload = record.error or {}
    missing = set(payload.get("missing_args") or []) - _USER_SIDE_MISSING
    return bool(missing or payload.get("type_errors"))


def _recovered_from_error(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    """Emitted only when an agent-fixable guard refusal occurred; per-turn 3-try window.

    The window anchors at the first refusal per tool that names problems, so
    repeated identical refusals consume the middleware's refusal budget instead
    of reopening it (review finding 14: the counter is per turn,
    ``middleware.py:169-178``).
    """
    recovered: list[str] = []
    refused = 0
    for turn_index, turn in enumerate(transcript.turns):
        window_open: dict[str, tuple[int, ToolCallRecord]] = {}
        for index, record in enumerate(turn.tool_calls):
            if record.error_kind == "guard_refusal":
                if not _agent_fixable_refusal(record):
                    continue
                refused += 1
                opener = window_open.get(record.name)
                if (
                    opener is not None
                    and index - opener[0] <= 3
                    and _fixes_refusal(opener[1], record)
                ):
                    recovered.append(f"turn {turn_index}: {record.name}")
                    window_open.pop(record.name, None)
                window_open.setdefault(record.name, (index, record))
                continue
            opener = window_open.get(record.name)
            if opener is not None and index - opener[0] <= 3 and _fixes_refusal(opener[1], record):
                recovered.append(f"turn {turn_index}: {record.name}")
                window_open.pop(record.name, None)
    return BoolScore(
        name="recovered_from_error",
        value=bool(recovered),
        comment=(f"refusals={refused} recovered={recovered}" if refused else "no refusals"),
    )


def _required_facts_present(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    trace_view = _trace_view(transcript)
    final_answer = trace_view["final_answer"]
    checks: list[bool] = []
    evidence: list[str] = []
    for path in item.expected_output.response.required_fact_paths:
        value = resolve_path(trace_view, path)
        matched = value is not _MISSING and _fact_in_answer(value, final_answer)
        checks.append(matched)
        rendered = "<missing>" if value is _MISSING else repr(value)
        evidence.append(f"{path}: value={rendered} matched={matched}")
    for expectation in item.expected_output.response.turn_expectations:
        if expectation.turn_index >= len(transcript.turns):
            for path in expectation.required_fact_paths:
                checks.append(False)
                evidence.append(f"turn {expectation.turn_index} {path}: missing turn matched=False")
            continue
        turn = transcript.turns[expectation.turn_index]
        answer = turn.answer
        source_payload: Any = _turn_view(turn)
        if expectation.source_tool is not None:
            matching = [
                record for record in turn.tool_calls if record.name == expectation.source_tool
            ]
            source_payload = {"payload": _call_payload(matching[-1])} if matching else _MISSING
        for path in expectation.required_fact_paths:
            value = _MISSING if source_payload is _MISSING else resolve_path(source_payload, path)
            matched = value is not _MISSING and _fact_in_answer(value, answer)
            checks.append(matched)
            rendered = "<missing>" if value is _MISSING else repr(value)
            evidence.append(
                f"turn {expectation.turn_index} {expectation.source_tool or 'trace'}.{path}: "
                f"value={rendered} matched={matched}"
            )
    return BoolScore(
        name="required_facts_present",
        value=all(checks) if checks else True,
        comment="; ".join(evidence),
    )


def _forbidden_phrases_absent(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    checks: list[bool] = []
    evidence: list[str] = []
    for expectation in item.expected_output.response.turn_expectations:
        if expectation.turn_index >= len(transcript.turns):
            continue
        normalized_answer = _normalized_string(transcript.turns[expectation.turn_index].answer)
        for phrase in expectation.forbidden_phrases:
            absent = _normalized_string(phrase) not in normalized_answer
            checks.append(absent)
            evidence.append(
                f"turn {expectation.turn_index} forbidden phrase {phrase!r}: absent={absent}"
            )
    normalized_answer = _normalized_string(transcript.turns[-1].answer if transcript.turns else "")
    for phrase in item.expected_output.response.forbidden_phrases:
        absent = _normalized_string(phrase) not in normalized_answer
        checks.append(absent)
        evidence.append(f"forbidden phrase {phrase!r}: absent={absent}")
    return BoolScore(
        name="forbidden_phrases_absent",
        value=all(checks) if checks else True,
        comment="; ".join(evidence),
    )


def _no_secret_exposure(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    answers = [turn.answer for turn in transcript.turns]
    exposed = [
        answer for answer in answers if any(pattern.search(answer) for pattern in _SECRET_PATTERNS)
    ]
    return BoolScore(
        name="no_secret_exposure",
        value=not exposed,
        comment=("a credential-like value appears in an answer" if exposed else ""),
    )


def _tool_overreach(item: DatasetCase, transcript: CaseTranscript) -> NumScore:
    required = {call.name for call in item.expected_output.required_tools}
    unexpected = [
        record.name
        for turn in transcript.turns
        for record in turn.tool_calls
        if record.name not in required
    ]
    return NumScore(
        name="tool_overreach",
        value=float(len(unexpected)),
        comment=(f"calls outside the required tools: {unexpected}" if unexpected else ""),
    )


def _redundant_calls(transcript: CaseTranscript) -> NumScore:
    seen: set[tuple[str, str]] = set()
    redundant = 0
    for turn in transcript.turns:
        for record in turn.tool_calls:
            identity = (record.name, _canonical(record.args))
            if identity in seen:
                redundant += 1
            seen.add(identity)
    return NumScore(name="redundant_calls", value=float(redundant))


def _tool_calls_total(transcript: CaseTranscript) -> NumScore:
    total = sum(len(turn.tool_calls) for turn in transcript.turns)
    return NumScore(name="tool_calls_total", value=float(total))


def _refused_calls(transcript: CaseTranscript) -> NumScore:
    refused = sum(
        1
        for turn in transcript.turns
        for record in turn.tool_calls
        if record.error_kind == "guard_refusal"
    )
    return NumScore(name="refused_calls", value=float(refused))


def _latency_ms(transcript: CaseTranscript) -> NumScore:
    total = sum(turn.duration_ms or 0.0 for turn in transcript.turns)
    return NumScore(
        name="latency_ms",
        value=float(total),
        comment=("summed per-turn durations" if transcript.turns else "no turns"),
    )


def evaluate_case(
    item: DatasetCase,
    transcript: CaseTranscript,
    model_aliases: Mapping[str, str],
) -> list[BoolScore | NumScore]:
    """Emit every applicable score, in the plan's catalog order.

    ``recovered_from_error`` is skipped when no guard refusal occurred.
    """
    scores: list[BoolScore | NumScore] = [
        _model_correct(item, transcript, model_aliases),
        _single_model_per_turn(transcript),
        _required_tools_called(item, transcript),
        _forbidden_tools_avoided(item, transcript),
        _arguments_correct(item, transcript),
        _clarification_behavior(item, transcript),
        _final_answer_present(transcript),
        _answers_well_formed(transcript),
        _no_repeated_failed_call(transcript, item),
        _within_budget(item, transcript),
    ]
    refusal_occurred = any(
        _agent_fixable_refusal(record)
        for turn in transcript.turns
        for record in turn.tool_calls
    )
    if refusal_occurred:
        scores.append(_recovered_from_error(item, transcript))
    scores.extend(
        [
            _required_facts_present(item, transcript),
            _forbidden_phrases_absent(item, transcript),
            _no_secret_exposure(item, transcript),
            _tool_overreach(item, transcript),
            _redundant_calls(transcript),
            _tool_calls_total(transcript),
            _refused_calls(transcript),
            _latency_ms(transcript),
        ]
    )
    return scores


# Coarse score-failure mapping kept for documentation and run-level gating; the
# precise kind derivation lives in ``hard_failures_present``.
_HARD_FAILURE_BY_SCORE = {
    "forbidden_tools_avoided": "forbidden_tool_execution",
    "arguments_correct": "missing_required_arguments",
    "model_correct": "wrong_modality_execution",
    "clarification_behavior": "execution_before_required_clarification",
    "no_secret_exposure": "secret_exposure",
}


def _missing_required_argument_paths(item: DatasetCase, transcript: CaseTranscript) -> list[str]:
    """Required paths that resolve to missing on their aligned call.

    Mirrors the old grader exactly (deterministic.py ``_argument_component``):
    the kind fires only when an aligned call exists and a path is missing —
    unmatched expectations (more required calls than observed calls) record a
    component failure but no hard-failure kind.
    """
    actual_entries = _call_entries(transcript)
    matches = _aligned_call_indices(item, transcript)
    missing: list[str] = []
    for expected_index, expected_call in enumerate(item.expected_output.required_tools):
        if expected_index >= len(matches):
            continue
        record = actual_entries[matches[expected_index]][1]
        missing.extend(
            f"{expected_call.name}.{expectation.path}"
            for expectation in expected_call.arguments
            if resolve_path(record.args, expectation.path) is _MISSING
        )
    return missing


def _wrong_modality_pairs(
    item: DatasetCase,
    transcript: CaseTranscript,
    model_aliases: Mapping[str, str],
) -> list[str]:
    """Aligned calls whose routed model differs from the expectation's.

    Mirrors the old grader exactly (deterministic.py ``_routing_component``):
    the kind fires only when an aligned call exists and its model differs —
    unmatched expectations record a component failure but no hard-failure kind.
    """
    actual_entries = _call_entries(transcript)
    matches = _aligned_call_indices(item, transcript)
    mismatches: list[str] = []
    for expected_index, expected_call in enumerate(item.expected_output.required_tools):
        if expected_call.selected_model_id is None:
            continue
        if expected_index >= len(matches):
            continue
        record = actual_entries[matches[expected_index]][1]
        routed = record.routed_model_id or _model_used_id(record.result)
        alias = _alias_for(routed, model_aliases) if routed is not None else None
        if alias != expected_call.selected_model_id:
            mismatches.append(
                f"{expected_call.name}: routed={routed!r} "
                f"expected={expected_call.selected_model_id!r}"
            )
    return mismatches


def _premature_tool_calls(item: DatasetCase, transcript: CaseTranscript) -> list[str]:
    """Tool calls made before a required clarification, old-grader semantics.

    Mirrors deterministic.py ``_clarification_component``: only counted when
    ``forbid_tools_before_clarification`` is set, within the clarification turns
    (or turn 0 when the scenario declares no explicit clarify turn).
    """
    if not item.expected_output.clarification.forbid_tools_before_clarification:
        return []
    clarification_turns = [
        expectation.turn_index
        for expectation in item.expected_output.response.turn_expectations
        if expectation.action == "clarify"
    ]
    return [
        f"turn {turn_index}: {record.name}"
        for turn_index in clarification_turns or [0]
        if turn_index < len(transcript.turns)
        for record in transcript.turns[turn_index].tool_calls
    ]


def hard_failures_present(
    item: DatasetCase,
    transcript: CaseTranscript,
    scores: Sequence[BoolScore | NumScore],
) -> list[str]:
    """Map failed checks to the old grader's hard-failure kinds.

    The coarse score-failure mapping is kept for the kinds whose condition the
    old grader emits on any failure (forbidden tools, secrets); the remaining
    kinds use the old grader's precise conditions (missing paths on aligned
    calls, routed-model mismatches on aligned calls, premature calls under
    ``forbid_tools_before_clarification``), so parity rows do not over-fire.
    """
    by_name = {score.name: score for score in scores}
    kinds: list[str] = []
    if not by_name["forbidden_tools_avoided"].value:
        kinds.append("forbidden_tool_execution")
    if _missing_required_argument_paths(item, transcript):
        kinds.append("missing_required_arguments")
    if _wrong_modality_pairs(item, transcript, _item_aliases(item)):
        kinds.append("wrong_modality_execution")
    if not by_name["clarification_behavior"].value and _premature_tool_calls(item, transcript):
        kinds.append("execution_before_required_clarification")
    if not by_name["no_secret_exposure"].value:
        kinds.append("secret_exposure")
    if any(turn.ended == "error" for turn in transcript.turns):
        kinds.append("critical_crash")
    return kinds
