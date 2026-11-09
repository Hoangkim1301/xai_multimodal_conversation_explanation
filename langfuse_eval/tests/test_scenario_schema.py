"""Tests for the dataset-item schema models (plan Task 1)."""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from langfuse_eval.scenario import ArgumentExpectation, DatasetCase


def minimal_case_dict() -> dict[str, Any]:
    return {
        "id": "demo-case-001",
        "input": {
            "models": [{"alias": "heart", "catalog_name": "heart-risk"}],
            "turns": [{"text": "Predict this patient.", "attachments": []}],
        },
        "expected_output": {
            "required_tools": [
                {
                    "name": "get_prediction",
                    "turn_index": 0,
                    "selected_model_id": "heart",
                    "arguments": [
                        {"path": "instance", "mode": "subset", "expected": {"age": 52}}
                    ],
                }
            ],
            "forbidden_tools": ["get_llm_opinion"],
            "clarification": {
                "require_clarification": False,
                "forbid_tools_before_clarification": False,
            },
            "response": {
                "turn_expectations": [
                    {
                        "turn_index": 0,
                        "action": "tool_call",
                        "source_tool": "get_prediction",
                        "required_fact_paths": ["payload.predicted_label"],
                    }
                ]
            },
            "hard_failures": [],
        },
        "metadata": {
            "schema_version": 1,
            "title": "Demo",
            "suite": "smoke",
            "difficulty": "basic",
            "severity": "normal",
            "capabilities": ["grounding"],
            "modalities": ["tabular"],
            "execution_profiles": ["live_server"],
            "budgets": {"max_agent_turns": 3, "timeout_seconds": 90, "max_tool_calls": 1},
            "legacy_repetitions": 1,
        },
    }


def test_minimal_case_round_trips(tmp_path) -> None:
    raw = minimal_case_dict()
    path = tmp_path / "case.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    case = DatasetCase.model_validate(loaded)
    revalidated = DatasetCase.model_validate(case.model_dump())
    assert revalidated == case


def test_unknown_extra_field_is_rejected() -> None:
    raw = minimal_case_dict()
    raw["unexpected_top_level"] = 1
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(raw)
    nested = minimal_case_dict()
    nested["input"]["unexpected_nested"] = 1
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(nested)


def test_numeric_tolerance_requires_tolerance() -> None:
    with pytest.raises(ValidationError):
        ArgumentExpectation(path="instance", mode="numeric_tolerance", expected=1.0)


def test_source_path_requires_source_path() -> None:
    with pytest.raises(ValidationError):
        ArgumentExpectation(path="instance", mode="source_path", expected="value")


def test_schema_version_must_be_1() -> None:
    raw = minimal_case_dict()
    raw["metadata"]["schema_version"] = 2
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(raw)


def test_attachment_path_outside_fixtures_is_accepted_by_the_model() -> None:
    raw = minimal_case_dict()
    raw["input"]["turns"][0]["attachments"] = ["some/other/place.png"]
    case = DatasetCase.model_validate(raw)
    assert case.input.turns[0].attachments == ["some/other/place.png"]


def test_require_clarification_needs_a_turn() -> None:
    raw = minimal_case_dict()
    raw["input"]["turns"] = []
    raw["expected_output"]["clarification"] = {
        "require_clarification": True,
        "forbid_tools_before_clarification": True,
    }
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(raw)
