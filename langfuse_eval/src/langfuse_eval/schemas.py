"""Loaders for the dataset JSON Schema files.

The schema files live in one place (``langfuse_eval/schemas/``) and ``push``
always sends exactly this file content, so two datasets created from the same
schema cannot drift apart (plan Review Focus 5).
"""

from __future__ import annotations

import json
from pathlib import Path

_SCHEMAS_DIR = Path(__file__).resolve().parent.parent.parent / "schemas"


def _load(name: str) -> dict:
    path = _SCHEMAS_DIR / name
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def input_schema() -> dict:
    """The dataset ``input_schema`` as a plain dict."""
    return _load("input_schema.json")


def expected_output_schema() -> dict:
    """The dataset ``expected_output_schema`` as a plain dict."""
    return _load("expected_output_schema.json")
