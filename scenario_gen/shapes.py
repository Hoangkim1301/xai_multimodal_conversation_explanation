"""Intents and conversation shapes. Built-in shapes plus shapes read from seed scenarios."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

# intent -> tool name (clarify and out_of_scope have no tool)
INSTANCE_INTENTS = {
    "get_prediction",
    "get_local_explanation",
    "explain_why_not",
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
}
PLAIN_INTENTS = {
    "get_global_explanation",
    "get_model_performance",
    "get_data_information",
    "get_model_information",
    "get_output_information",
}
TOOL_INTENTS = INSTANCE_INTENTS | PLAIN_INTENTS
SPECIAL_INTENTS = {"clarify", "out_of_scope"}
ALL_INTENTS = TOOL_INTENTS | SPECIAL_INTENTS
LABEL_ARG = {"explain_why_not": "expected_label", "explain_how_to_be_that": "target_label"}

# Built-in shapes: one turn per function, then the special cases.
BUILTIN_SHAPES: list[tuple[str, ...]] = [
    ("get_prediction",),
    ("get_local_explanation",),
    ("explain_why_not",),
    ("explain_how_to_be_that",),
    ("explain_how_to_still_be_this",),
    ("get_global_explanation",),
    ("get_model_performance",),
    ("get_data_information",),
    ("get_model_information",),
    ("get_output_information",),
    ("clarify",),
    ("out_of_scope",),
]


def shape_from_seed(path: Path) -> tuple[str, ...] | None:
    """Intent order of a seed scenario, or None when it uses unsupported tools."""
    from langfuse_eval.scenario import DatasetCase

    case = DatasetCase.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    n = len(case.input.turns)
    tools: dict[int, str] = {}
    for tool in case.expected_output.required_tools:
        tools.setdefault(tool.turn_index or 0, tool.name)
    actions = {t.turn_index: t.action for t in case.expected_output.response.turn_expectations}
    shape: list[str] = []
    for i in range(n):
        if i in tools:
            intent = tools[i]
        elif actions.get(i) == "clarify":
            intent = "clarify"
        else:
            intent = "out_of_scope"
        if intent not in ALL_INTENTS:
            logger.warning("seed %s: unsupported intent %s, skipped", path, intent)
            return None
        shape.append(intent)
    return tuple(shape)


def load_seed_shapes(paths: list[Path]) -> list[tuple[str, ...]]:
    seen: list[tuple[str, ...]] = []
    for path in paths:
        shape = shape_from_seed(path)
        if shape and shape not in seen and shape not in BUILTIN_SHAPES:
            seen.append(shape)
    return seen
