"""Reasoning helpers shared by the provider chat models.

Reasoning is carried as `thinking` content blocks. Stream chunks merge by `index`
(langchain_core merges list items that share an index), so each step keeps one
thinking block and one text block.
"""

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

REASONING_FIELDS = ("reasoning", "reasoning_content", "reasoning_text")
THINKING_INDEX = 0
TEXT_INDEX = 1


def first_reasoning(payload: Mapping[str, Any] | None) -> str:
    """Return the first non-empty reasoning field of a message or delta.

    A field that is present but not a string is logged and ignored.
    """
    if not payload:
        return ""
    for field in REASONING_FIELDS:
        value = payload.get(field)
        if value is None:
            continue
        if not isinstance(value, str):
            logger.warning(
                "Ignoring non-string reasoning field %r (%s)", field, type(value).__name__
            )
            continue
        if value != "":
            return value
    return ""


def thinking_block(text: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "index": THINKING_INDEX}


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text, "index": TEXT_INDEX}


def build_content(reasoning: str, text: str | None) -> list[dict[str, Any]]:
    """Return content blocks for reasoning and text; an empty list when both are empty."""
    blocks: list[dict[str, Any]] = []
    if reasoning:
        blocks.append(thinking_block(reasoning))
    if text:
        blocks.append(text_block(text))
    return blocks
