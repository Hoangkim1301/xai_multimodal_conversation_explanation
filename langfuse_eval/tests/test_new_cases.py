"""Tests for the 8 new coverage cases (plan Task 5)."""

from __future__ import annotations

import pathlib

import yaml

from langfuse_eval.push import leak_rule_issue
from langfuse_eval.scenario import DatasetCase

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENARIOS_DIR = REPO_ROOT / "langfuse_eval" / "scenarios"
SUITES_DIR = REPO_ROOT / "langfuse_eval" / "suites"

NEW_SUITE_BY_ID = {
    "out-of-scope-decline-093": "smoke",
    "out-of-scope-image-decline-094": "smoke",
    "tool-error-recovery-095": "extreme",
    "counter-intuitive-prediction-096": "diabetes",
    "ambiguous-model-question-097": "registered-model-coverage",
    "explanation-drilldown-098": "agent-context",
    "regressor-performance-099": "registered-model-coverage",
    "model-information-limit-100": "smoke",
}

NEW_DIFFICULTY = {
    "out-of-scope-decline-093": "standard",
    "out-of-scope-image-decline-094": "standard",
    "tool-error-recovery-095": "adversarial",
    "counter-intuitive-prediction-096": "standard",
    "ambiguous-model-question-097": "standard",
    "explanation-drilldown-098": "complex",
    "regressor-performance-099": "standard",
    "model-information-limit-100": "basic",
}


def _new_case_files() -> list[pathlib.Path]:
    files = []
    for path in SCENARIOS_DIR.glob("*.yaml"):
        stem = path.stem
        if stem[:3].isdigit() and 93 <= int(stem[:3]) <= 100:
            files.append(path)
    return sorted(files)


def test_exactly_eight_new_case_files_exist() -> None:
    files = _new_case_files()
    assert len(files) == 8, f"expected 8 new cases, found {[p.name for p in files]}"
    assert sorted(int(p.stem[:3]) for p in files) == list(range(93, 101))


def test_new_cases_parse_declare_source_and_have_a_nonempty_oracle() -> None:
    for path in _new_case_files():
        case = DatasetCase.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        assert case.metadata.source == "new", path.name
        assert len(case.input.turns) >= 1, path.name
        expected = case.expected_output
        nonempty = bool(
            expected.required_tools
            or expected.forbidden_tools
            or expected.hard_failures
            or expected.response.turn_expectations
            or expected.clarification.require_clarification
        )
        assert nonempty, f"{path.name}: oracle is empty"


def test_new_case_ids_are_globally_unique() -> None:
    all_ids = [
        DatasetCase.model_validate(yaml.safe_load(p.read_text(encoding="utf-8"))).id
        for p in sorted(SCENARIOS_DIR.glob("*.yaml"))
    ]
    assert len(all_ids) == len(set(all_ids)), "scenario ids must be globally unique"


def test_new_cases_pass_the_leak_rule() -> None:
    for path in _new_case_files():
        case = DatasetCase.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        issue = leak_rule_issue(case)
        assert issue is None, f"{path.name}: {issue}"


def test_suite_manifests_list_the_new_ids_with_consistent_counts() -> None:
    manifest_paths = {p.stem: p for p in SUITES_DIR.glob("*.yaml")}
    for scenario_id, suite in NEW_SUITE_BY_ID.items():
        manifest = yaml.safe_load(
            (manifest_paths[suite]).read_text(encoding="utf-8")
        )
        assert scenario_id in manifest["scenario_ids"], (
            f"{suite} manifest is missing {scenario_id}"
        )

    # Difficulty counts in manifests stay consistent with the actual files.
    for suite, manifest_path in manifest_paths.items():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        counts = manifest.get("required_difficulty_counts")
        if counts is None:
            continue
        actual: dict[str, int] = {}
        for path in SCENARIOS_DIR.glob("*.yaml"):
            case = DatasetCase.model_validate(
                yaml.safe_load(path.read_text(encoding="utf-8"))
            )
            if case.metadata.suite != suite:
                continue
            actual[case.metadata.difficulty] = (
                actual.get(case.metadata.difficulty, 0) + 1
            )
        assert counts == actual, (
            f"{suite} manifest difficulty counts {counts} != actual {actual}"
        )
