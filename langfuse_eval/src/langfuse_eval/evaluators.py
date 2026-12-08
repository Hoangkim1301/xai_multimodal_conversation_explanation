"""Deterministic code scores for the SIMXAI benchmark.

Five scores, all pure (no LLM, no Langfuse, transcript only):

* ``required_tools_called``: the scenario's required tools were called, in order (parsing).
* ``arguments_correct``: the arguments of the required calls match the expectation (parsing).
* ``within_budget``: the tool-call count stays inside the scenario budget (soft score).
* ``latency_ms``: wall-clock time of the case, summed over its turns.
* ``tokens_total``: tokens the agent's own model calls used, summed over the turns.

Every other deterministic score was removed on 2026-12-09 (see ``judges/README.md``); the
comparison helpers are ports of ``evaluation/src/simxai_eval/scoring/deterministic.py``.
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
from langfuse_eval.transcript import CaseTranscript, CaseTurn, ToolCallRecord

_MISSING = object()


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


class BoolScore(BaseModel):
    name: str
    value: bool
    comment: str = ""


class NumScore(BaseModel):
    name: str
    value: float
    comment: str = ""


def _required_tools_called(item: DatasetCase, transcript: CaseTranscript) -> BoolScore:
    matched = _match_required_call_indices(item, transcript) is not None
    required = [call.name for call in item.expected_output.required_tools]
    actual = [record.name for _, record in _call_entries(transcript)]
    return BoolScore(
        name="required_tools_called",
        value=matched,
        comment=f"required={required} actual={actual}",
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


def _latency_ms(transcript: CaseTranscript) -> NumScore:
    total = sum(turn.duration_ms or 0.0 for turn in transcript.turns)
    return NumScore(
        name="latency_ms",
        value=float(total),
        comment=("summed per-turn durations" if transcript.turns else "no turns"),
    )


def _tokens_total(transcript: CaseTranscript) -> NumScore | None:
    """Agent tokens over all turns; ``None`` when no turn recorded usage (old snapshots)."""
    counts = [turn.tokens_total for turn in transcript.turns if turn.tokens_total is not None]
    if not counts:
        return None
    return NumScore(name="tokens_total", value=float(sum(counts)))


def evaluate_case(
    item: DatasetCase,
    transcript: CaseTranscript,
) -> list[BoolScore | NumScore]:
    """Emit the five scores; ``tokens_total`` only when the transcript has token usage."""
    scores: list[BoolScore | NumScore] = [
        _required_tools_called(item, transcript),
        _arguments_correct(item, transcript),
        _within_budget(item, transcript),
        _latency_ms(transcript),
    ]
    tokens = _tokens_total(transcript)
    if tokens is not None:
        scores.append(tokens)
    return scores
