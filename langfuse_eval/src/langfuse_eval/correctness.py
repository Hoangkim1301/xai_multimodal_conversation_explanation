"""Pinned expected answers for the gallery correctness judge.

A scenario turn may carry a human-written ``expected_answer`` (``expected_output.response.
turn_expectations``). ``correctness_langfuse`` (``gallery_xai``) compares each turn's answer with
that pin. A turn without a pin, or with a ``NOT PINNED`` placeholder, gets no correctness score.
"""

from __future__ import annotations

from typing import Any

from langfuse_eval.judge_inprocess import _as_mapping

NOT_PINNED = "NOT PINNED"
NO_TOOL_RESULTS = "(no tool results)"


def pinned_expectations(expected_output: Any) -> dict[int, str]:
    """Turn index -> human-written ``expected_answer``; unpinned placeholders are skipped."""
    response = _as_mapping(_as_mapping(expected_output).get("response"))
    pinned: dict[int, str] = {}
    for entry in response.get("turn_expectations") or []:
        entry_map = _as_mapping(entry)
        text = str(entry_map.get("expected_answer") or "").strip()
        index = entry_map.get("turn_index")
        if text and not text.startswith(NOT_PINNED) and isinstance(index, int):
            pinned[index] = text
    return pinned
