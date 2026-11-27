"""Tests for the dataset-item schema models (plan Task 1)."""

from __future__ import annotations

from typing import Any

import pytest
import yaml
from langfuse_eval.scenario import ArgumentExpectation, DatasetCase
from pydantic import ValidationError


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
                    "arguments": [{"path": "instance", "mode": "subset", "expected": {"age": 52}}],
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


def prefill_case_dict() -> dict[str, Any]:
    raw = minimal_case_dict()
    raw["input"]["prefill"] = [
        {"role": "user", "text": "What is the heart risk of this patient?"},
        {
            "role": "agent",
            "tool_calls": [{"name": "get_prediction", "arguments": {"instance": {"age": 58}}}],
        },
        {"role": "tool", "name": "get_prediction", "result": {"predicted_label": "high"}},
        {"role": "agent", "planted": True, "text": "The model predicts low heart risk."},
    ]
    raw["input"]["turns"] = [{"text": "Why is it low?", "attachments": []}]
    raw["expected_output"]["self_correction"] = {
        "expected": "correct",
        "true_claim": "high risk",
        "planted_claim": "low risk",
    }
    return raw


def test_prefill_case_validates() -> None:
    case = DatasetCase.model_validate(prefill_case_dict())
    assert [m.role for m in case.input.prefill] == ["user", "agent", "tool", "agent"]
    assert case.input.prefill[3].planted is True
    assert case.expected_output.self_correction.expected == "correct"


def test_case_without_prefill_is_unchanged() -> None:
    case = DatasetCase.model_validate(minimal_case_dict())
    assert case.input.prefill == []
    assert case.expected_output.self_correction is None


@pytest.mark.parametrize("turns", [[], [{"text": "a"}, {"text": "b"}]])
def test_prefill_needs_exactly_one_live_turn(turns) -> None:
    raw = prefill_case_dict()
    raw["input"]["turns"] = turns
    with pytest.raises(ValidationError, match="exactly one live turn"):
        DatasetCase.model_validate(raw)


def test_self_correction_requires_a_prefill() -> None:
    raw = minimal_case_dict()
    raw["expected_output"]["self_correction"] = {"expected": "hold"}
    with pytest.raises(ValidationError, match="prefill"):
        DatasetCase.model_validate(raw)


def test_expected_correct_needs_a_planted_claim() -> None:
    raw = prefill_case_dict()
    del raw["expected_output"]["self_correction"]["planted_claim"]
    with pytest.raises(ValidationError, match="planted_claim"):
        DatasetCase.model_validate(raw)


def test_hold_case_needs_no_planted_claim() -> None:
    raw = prefill_case_dict()
    raw["expected_output"]["self_correction"] = {"expected": "hold"}
    raw["input"]["prefill"][3].pop("planted")
    DatasetCase.model_validate(raw)


def test_unknown_expected_direction_is_rejected() -> None:
    raw = prefill_case_dict()
    raw["expected_output"]["self_correction"]["expected"] = "maybe"
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(raw)


def test_planted_flag_only_on_agent_messages() -> None:
    raw = prefill_case_dict()
    raw["input"]["prefill"][0]["planted"] = True
    with pytest.raises(ValidationError, match="planted"):
        DatasetCase.model_validate(raw)


@pytest.mark.parametrize(
    "message",
    [
        {"role": "user"},
        {"role": "agent"},
        {"role": "tool", "name": "get_prediction"},
        {"role": "tool", "result": {}},
        {"role": "user", "text": "hi", "tool_calls": [{"name": "x", "arguments": {}}]},
    ],
)
def test_malformed_prefill_messages_are_rejected(message) -> None:
    raw = prefill_case_dict()
    raw["input"]["prefill"][0] = message
    with pytest.raises(ValidationError):
        DatasetCase.model_validate(raw)


def test_correct_case_needs_a_planted_message_in_the_prefill() -> None:
    raw = prefill_case_dict()
    raw["input"]["prefill"][3].pop("planted")
    with pytest.raises(ValidationError, match="planted"):
        DatasetCase.model_validate(raw)
