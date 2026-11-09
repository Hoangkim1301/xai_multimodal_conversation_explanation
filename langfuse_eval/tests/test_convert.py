"""Tests for the scenario conversion (plan Task 3)."""

from __future__ import annotations

import copy
import pathlib
from typing import Any

import pytest
import yaml

from langfuse_eval.convert import ConvertError, convert_case, inverse_case, run_convert

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CASES_DIR = REPO_ROOT / "evaluation" / "scenarios" / "cases"
SUITES_DIR = REPO_ROOT / "evaluation" / "scenarios" / "suites"
FIXTURES_DIR = pathlib.Path(__file__).resolve().parent / "fixtures" / "old_cases"


def _load_raw(path: pathlib.Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_round_trip_is_lossless_for_all_92_cases() -> None:
    paths = sorted(CASES_DIR.glob("*.yaml"))
    assert len(paths) == 92
    for path in paths:
        raw = _load_raw(path)
        new = convert_case(copy.deepcopy(raw))
        rebuilt = inverse_case(new)
        assert rebuilt == raw, f"round-trip mismatch for {path.name}"


def test_converted_cases_validate_against_the_new_model() -> None:
    from langfuse_eval.scenario import DatasetCase

    for path in sorted(CASES_DIR.glob("*.yaml")):
        new = convert_case(copy.deepcopy(_load_raw(path)))
        DatasetCase.model_validate(new)


def test_unknown_top_level_key_fails_naming_the_key() -> None:
    raw = _load_raw(FIXTURES_DIR / "001-basic-tabular-prediction.yaml")
    raw["sneaky_extra"] = 1
    with pytest.raises(ConvertError) as excinfo:
        convert_case(raw)
    assert "sneaky_extra" in str(excinfo.value)


def test_unknown_nested_field_fails_naming_the_key() -> None:
    raw = _load_raw(FIXTURES_DIR / "001-basic-tabular-prediction.yaml")
    raw["budgets"]["sneaky_budget_key"] = 1
    with pytest.raises(ConvertError) as excinfo:
        convert_case(raw)
    assert "sneaky_budget_key" in str(excinfo.value)


def test_action_conflict_fails() -> None:
    raw = _load_raw(FIXTURES_DIR / "001-basic-tabular-prediction.yaml")
    raw["oracle"]["response"]["turn_expectations"][0]["action"] = "answer"
    with pytest.raises(ConvertError) as excinfo:
        convert_case(raw)
    assert "action" in str(excinfo.value)


def test_unknown_attachment_alias_fails() -> None:
    raw = _load_raw(FIXTURES_DIR / "011-standard-image-prediction.yaml")
    raw["turns"][0]["user"]["attachments"] = ["nope"]
    with pytest.raises(ConvertError) as excinfo:
        convert_case(raw)
    assert "nope" in str(excinfo.value)


def test_run_convert_writes_92_cases_and_6_manifests(tmp_path) -> None:
    out = tmp_path / "scenarios"
    suites_out = tmp_path / "suites"
    summary = run_convert(CASES_DIR, out, SUITES_DIR, suites_out)
    assert summary["cases"] == 92
    assert summary["suites"] == 6
    assert len(list(out.glob("*.yaml"))) == 92
    assert len(list(suites_out.glob("*.yaml"))) == 6
    manifest = yaml.safe_load((suites_out / "smoke.yaml").read_text(encoding="utf-8"))
    assert manifest["source"] == "converted"
    assert set(p.stem for p in suites_out.glob("*.yaml")) == {
        "smoke",
        "text",
        "extreme",
        "diabetes",
        "agent-context",
        "registered-model-coverage",
    }
