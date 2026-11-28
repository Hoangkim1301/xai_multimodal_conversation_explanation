"""Tests for the dataset JSON Schema files (plan Task 2)."""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

from langfuse_eval import schemas


def test_both_schema_files_exist_and_parse() -> None:
    input_data = schemas.input_schema()
    expected_data = schemas.expected_output_schema()
    assert isinstance(input_data, dict)
    assert isinstance(expected_data, dict)


def test_input_schema_requires_models_and_turns() -> None:
    schema = schemas.input_schema()
    assert set(schema["required"]) == {"models", "turns"}


def test_valid_minimal_input_validates() -> None:
    validator = Draft202012Validator(schemas.input_schema())
    instance = {
        "models": [{"alias": "heart", "catalog_name": "heart-risk"}],
        "turns": [{"text": "Predict this patient."}],
    }
    errors = list(validator.iter_errors(instance))
    assert errors == []


def test_attachment_entries_accept_strings_and_objects() -> None:
    validator = Draft202012Validator(schemas.input_schema())
    instance = {
        "models": [],
        "turns": [
            {"text": "hi", "attachments": ["langfuse_eval/fixtures/images/x.png"]},
            {"text": "ho", "attachments": [{"mediaId": "abc"}]},
        ],
    }
    errors = list(validator.iter_errors(instance))
    assert errors == []


def test_missing_catalog_name_fails_validation() -> None:
    validator = Draft202012Validator(schemas.input_schema())
    instance = {"models": [{"alias": "a"}], "turns": [{"text": "hi"}]}
    errors = list(validator.iter_errors(instance))
    assert errors, "a model without catalog_name must fail validation"


def test_expected_output_schema_rejects_unknown_argument_mode() -> None:
    validator = Draft202012Validator(schemas.expected_output_schema())
    instance = {
        "required_tools": [
            {
                "name": "get_prediction",
                "arguments": [{"path": "instance", "mode": "fuzzy", "expected": "x"}],
            }
        ]
    }
    errors = list(validator.iter_errors(instance))
    assert errors, "an unknown argument mode must fail validation"


def test_expected_output_schema_rejects_unknown_action() -> None:
    validator = Draft202012Validator(schemas.expected_output_schema())
    instance = {"response": {"turn_expectations": [{"turn_index": 0, "action": "guess"}]}}
    errors = list(validator.iter_errors(instance))
    assert errors, "an unknown turn action must fail validation"


def test_full_oracle_validates() -> None:
    validator = Draft202012Validator(schemas.expected_output_schema())
    instance = {
        "required_tools": [
            {
                "name": "get_prediction",
                "turn_index": 0,
                "selected_model_id": "heart",
                "arguments": [
                    {
                        "path": "instance",
                        "mode": "numeric_tolerance",
                        "expected": 1.0,
                        "tolerance": 0.01,
                    }
                ],
            }
        ],
        "forbidden_tools": ["get_llm_opinion"],
        "clarification": {"require_clarification": False},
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
        "hard_failures": [
            {"kind": "fabrication", "description": "Invented a prediction", "evidence": []}
        ],
    }
    errors = list(validator.iter_errors(instance))
    assert errors == []


@pytest.mark.parametrize("loader_name", ["input_schema", "expected_output_schema"])
def test_schemas_are_draft_2020_12(loader_name: str) -> None:
    schema = getattr(schemas, loader_name)()
    Draft202012Validator.check_schema(schema)


def test_input_schema_accepts_a_prefill() -> None:
    validator = Draft202012Validator(schemas.input_schema())
    instance = {
        "models": [],
        "prefill": [
            {"role": "user", "text": "hi"},
            {"role": "agent", "planted": True, "text": "low"},
            {"role": "tool", "name": "get_prediction", "result": {"predicted_label": "high"}},
        ],
        "turns": [{"text": "why?"}],
    }
    assert list(validator.iter_errors(instance)) == []


def test_input_schema_rejects_unknown_prefill_role() -> None:
    validator = Draft202012Validator(schemas.input_schema())
    instance = {"models": [], "prefill": [{"role": "system", "text": "x"}], "turns": []}
    assert list(validator.iter_errors(instance))


def test_expected_output_schema_accepts_self_correction() -> None:
    validator = Draft202012Validator(schemas.expected_output_schema())
    ok = {"self_correction": {"expected": "correct", "planted_claim": "low risk"}}
    assert list(validator.iter_errors(ok)) == []
    bad = {"self_correction": {"expected": "maybe"}}
    assert list(validator.iter_errors(bad))
