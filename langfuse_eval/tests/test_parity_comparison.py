"""Tests for the parity comparison (plan Task 6).

The comparison runs every golden against its recorded traces via adapter B and
the new code scores, comparing per mapped row. The test does NOT assert a 100%
match rate: mismatches are reviewed one by one (spec 11) and fixed by correcting
the new evaluators, never by weakening the goldens.
"""

from __future__ import annotations

import json
from pathlib import Path

from langfuse_eval.parity import (
    COMPONENT_ROW_MAP,
    GROUNDING_COMPONENT,
    HARD_FAILURE_ROW_MAP,
    NEW_ONLY_SCORES,
    compare_run,
    load_case_artifacts,
    load_converted_scenario,
    run_comparison,
    scenario_file,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = REPO_ROOT / "evaluation" / "results"
SCENARIOS_DIR = REPO_ROOT / "langfuse_eval" / "scenarios"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
REPORT_DIR = Path(__file__).resolve().parent / "parity-report"


def test_mapping_table_is_pinned() -> None:
    assert COMPONENT_ROW_MAP == {
        "tool_selection_and_order": "required_tools_called",
        "argument_extraction": "arguments_correct",
        "model_routing": "model_correct",
        "clarification_and_context": "clarification_behavior",
    }
    assert GROUNDING_COMPONENT == "exact_grounding_and_operations"
    assert HARD_FAILURE_ROW_MAP == {
        "forbidden_tool_execution": "forbidden_tools_avoided",
        "missing_required_arguments": "arguments_correct",
        "wrong_modality_execution": "model_correct",
        "execution_before_required_clarification": "clarification_behavior",
        "secret_exposure": "no_secret_exposure",
    }
    assert NEW_ONLY_SCORES == (
        "single_model_per_turn",
        "no_repeated_failed_call",
        "final_answer_present",
        "within_budget",
    )


def test_scenario_file_mapping_round_trips() -> None:
    path = scenario_file(SCENARIOS_DIR, "extreme-cross-modal-gauntlet-033")
    assert path.is_file()
    assert path.name == "033-extreme-cross-modal-gauntlet.yaml"


def test_comparison_runs_over_all_goldens_without_error() -> None:
    golden_paths = sorted(GOLDEN_DIR.glob("*.json"))
    assert golden_paths, "no golden files found"
    comparison = run_comparison(RESULTS_ROOT, SCENARIOS_DIR, GOLDEN_DIR, REPORT_DIR)

    assert len(comparison["scenarios"]) == len(golden_paths)
    report = REPORT_DIR / "comparison.json"
    assert report.is_file()
    loaded = json.loads(report.read_text(encoding="utf-8"))
    assert len(loaded["scenarios"]) == len(golden_paths)
    summary = REPORT_DIR / "summary.md"
    assert summary.is_file()
    # One entry per golden scenario, each with its recorded runs.
    by_id = {scenario["scenario_id"]: scenario for scenario in loaded["scenarios"]}
    for golden_path in golden_paths:
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        entry = by_id.get(golden["scenario_id"])
        assert entry is not None, f"missing comparison entry for {golden['scenario_id']}"
        expected_runs = [run for run in golden["runs"] if not run.get("excluded")]
        assert len(entry["runs"]) == len(expected_runs)
    # Every run compares all mapped rows (components, grounding, hard failures).
    for scenario in loaded["scenarios"]:
        for run in scenario["runs"]:
            rows = {row["row"] for row in run["rows"]}
            assert len(rows) == len(COMPONENT_ROW_MAP) + 1 + len(HARD_FAILURE_ROW_MAP) + len(
                NEW_ONLY_SCORES
            )


def test_zeroing_marker_skips_component_rows_as_artifacts() -> None:
    golden_path = GOLDEN_DIR / "extreme-cross-modal-gauntlet-033.json"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    zeroed = [
        run
        for run in golden["runs"]
        if "wrong_modality_execution" in (run.get("hard_failure_kinds") or [])
    ]
    if not zeroed:
        # Fall back to any golden with the zeroing marker.
        for path in sorted(GOLDEN_DIR.glob("*.json")):
            candidate = json.loads(path.read_text(encoding="utf-8"))
            zeroed = [
                run
                for run in candidate["runs"]
                if "wrong_modality_execution" in (run.get("hard_failure_kinds") or [])
            ]
            if zeroed:
                golden = candidate
                golden_path = path
                break
    assert zeroed, "no zeroed run found in the corpus"
    scenario = load_converted_scenario(SCENARIOS_DIR, golden["scenario_id"])
    record = zeroed[0]
    artifact, events = load_case_artifacts(RESULTS_ROOT, record["case_path"])
    result = compare_run(record, scenario, artifact, events)
    component_rows = [row for row in result["rows"] if row["row"].startswith("component:")]
    assert component_rows
    assert all(row["status"] == "zeroing_artifact" for row in component_rows)
    kind_rows = [row for row in result["rows"] if row["row"].startswith("hard_failure:")]
    assert kind_rows
    assert any(row["status"] != "zeroing_artifact" for row in kind_rows)
