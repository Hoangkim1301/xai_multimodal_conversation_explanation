"""Checks that hold for every scenario file and suite manifest in the repo."""

from __future__ import annotations

import pathlib

import yaml
from langfuse_eval.push import leak_rule_issue
from langfuse_eval.scenario import DatasetCase

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENARIOS_DIR = REPO_ROOT / "langfuse_eval" / "scenarios"
SUITES_DIR = REPO_ROOT / "langfuse_eval" / "suites"
BENCHMARK_IDS = REPO_ROOT / "langfuse_eval" / "multiturn_benchmark_ids.txt"


def _cases() -> list[DatasetCase]:
    return [
        DatasetCase.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
        for p in sorted(SCENARIOS_DIR.glob("*.yaml"))
    ]


def test_scenarios_are_exactly_the_benchmark_ids() -> None:
    ids = [case.id for case in _cases()]
    assert len(ids) == len(set(ids)), "scenario ids must be globally unique"
    assert set(ids) == set(BENCHMARK_IDS.read_text(encoding="utf-8").split())


def test_every_case_has_a_nonempty_oracle() -> None:
    for case in _cases():
        expected = case.expected_output
        nonempty = bool(
            expected.required_tools
            or expected.forbidden_tools
            or expected.response.turn_expectations
            or expected.clarification.require_clarification
            or expected.self_correction
        )
        assert nonempty, f"{case.id}: oracle is empty"


def test_every_case_passes_the_leak_rule() -> None:
    for case in _cases():
        issue = leak_rule_issue(case)
        assert issue is None, f"{case.id}: {issue}"


def test_suite_manifests_match_the_scenarios() -> None:
    by_suite: dict[str, set[str]] = {}
    for case in _cases():
        by_suite.setdefault(case.metadata.suite, set()).add(case.id)
    manifests = {
        p.stem: set(yaml.safe_load(p.read_text(encoding="utf-8"))["scenario_ids"])
        for p in SUITES_DIR.glob("*.yaml")
    }
    assert manifests == by_suite
