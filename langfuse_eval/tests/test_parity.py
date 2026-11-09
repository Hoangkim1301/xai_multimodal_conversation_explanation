"""Tests for the parity golden harness (plan Task 6)."""

from __future__ import annotations

import json
import pathlib

import pytest

from langfuse_eval.parity import (
    audit_recorded_ids,
    build_goldens,
    load_golden,
    recompute_run,
    recorded_runs,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "evaluation" / "results"
SCENARIOS_ROOT = REPO_ROOT / "evaluation" / "scenarios" / "cases"
GOLDEN_DIR = pathlib.Path(__file__).resolve().parent / "golden"

FIVE_COMPONENTS = {
    "tool_selection_and_order",
    "argument_extraction",
    "model_routing",
    "clarification_and_context",
    "exact_grounding_and_operations",
}


def _usable_runs():
    return [run for run in recorded_runs(RESULTS_ROOT) if not run["excluded"]]


def test_golden_dir_covers_every_usable_recorded_scenario() -> None:
    golden_ids = {p.stem for p in GOLDEN_DIR.glob("*.json")}
    usable_ids = {run["scenario_id"] for run in _usable_runs()}
    assert usable_ids, "no usable recorded runs found"
    assert golden_ids == usable_ids


def test_component_names_match_the_five_grader_components() -> None:
    for scenario_id in {run["scenario_id"] for run in _usable_runs()}:
        golden = load_golden(GOLDEN_DIR, scenario_id)
        for run in golden["runs"]:
            if run["excluded"]:
                continue
            assert set(run["components"]) == FIVE_COMPONENTS


def test_determinism_pin_recomputes_every_run_bit_for_bit() -> None:
    checked = 0
    for scenario_id in {run["scenario_id"] for run in _usable_runs()}:
        golden = load_golden(GOLDEN_DIR, scenario_id)
        for run in golden["runs"]:
            if run["excluded"]:
                continue
            recomputed = recompute_run(
                RESULTS_ROOT, {**run, "scenario_id": scenario_id}, SCENARIOS_ROOT
            )
            assert recomputed["components"] == run["components"]
            assert recomputed["total_points"] == run["total_points"]
            assert recomputed["hard_failure_kinds"] == run["hard_failure_kinds"]
            checked += 1
    assert checked >= 200, f"expected at least 200 usable runs, checked {checked}"


def test_unknown_recorded_id_fails_the_audit() -> None:
    with pytest.raises(Exception) as excinfo:
        audit_recorded_ids({"bogus-unknown-id-999"}, {"known-case-001"})
    assert "bogus-unknown-id-999" in str(excinfo.value)


def test_build_goldens_is_deterministic(tmp_path) -> None:
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    summary_a = build_goldens(RESULTS_ROOT, SCENARIOS_ROOT, out_a)
    summary_b = build_goldens(RESULTS_ROOT, SCENARIOS_ROOT, out_b)
    assert summary_a["scenarios"] == summary_b["scenarios"]
    assert summary_a["runs_included"] == summary_b["runs_included"]
    for path in sorted(out_a.glob("*.json")):
        other = out_b / path.name
        assert json.loads(other.read_text(encoding="utf-8")) == json.loads(
            path.read_text(encoding="utf-8")
        )
