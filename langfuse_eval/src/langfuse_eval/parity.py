"""Parity harness: pin the existing deterministic grader's verdicts as golden files.

Read-only use of ``evaluation/``. The golden files record, for every usable
recorded case run, the old grader's per-component verdict, hard-failure kinds
and total points, so Plan 3's new code scores must reproduce them on the same
recorded traces.

Deviations from the plan's literal text (documented in the plan report): the
recorded artifact layout nests ``case.json`` under
``results/<kind>/<run-id>/cases/<case_run_id>/<scenario_id>/<repetition>/``,
so enumeration walks each run's ``run-index.json`` (v2) instead of the plan's
``evaluation/results/*/cases/*`` glob; runs are included by ``status``
(``completed``/``failed``) rather than by a ``passed``/``failed`` verdict,
because the recorded corpus contains no ``passed`` status and the semantic
verdict (``evaluator_failure`` on most completed runs) does not affect the
deterministic golden; and golden records are keyed by ``case_run_id`` because
up to 18 recorded runs share one ``(scenario_id, repetition)`` pair.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from langfuse_eval.evaluators import evaluate_case, hard_failures_present
from langfuse_eval.scenario import DatasetCase
from langfuse_eval.transcript import build_transcript_from_trace_events

_USABLE_STATUSES = {"completed", "failed"}


class ParityError(Exception):
    """Raised when the golden audit or a run cannot be processed."""


def recorded_runs(results_root: Path) -> list[dict[str, Any]]:
    """Enumerate every recorded v2 case run under ``evaluation/results``."""
    results_root = Path(results_root)
    records: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for run_dir in sorted(results_root.glob("runs/*")):
        index_path = run_dir / "run-index.json"
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            for entry in index.get("cases", []):
                case_path = run_dir / entry["case_path"]
                records.append(
                    {
                        "run_id": index.get("run_id", run_dir.name),
                        "case_run_id": entry["case_run_id"],
                        "scenario_id": entry["scenario_id"],
                        "repetition": entry["repetition"],
                        "status": entry["status"],
                        "case_path": case_path.relative_to(results_root),
                    }
                )
                seen.add(case_path)
        else:  # v2 runs without an index: fall back to the artifact layout
            for case_path in sorted(run_dir.rglob("case.json")):
                if case_path in seen:
                    continue
                artifact = json.loads(case_path.read_text(encoding="utf-8"))
                records.append(
                    {
                        "run_id": run_dir.name,
                        "case_run_id": artifact["case_run_id"],
                        "scenario_id": artifact["scenario_id"],
                        "repetition": artifact["repetition"],
                        "status": artifact["status"],
                        "case_path": case_path.relative_to(results_root),
                    }
                )
                seen.add(case_path)
    for run_dir in sorted(results_root.glob("service-runs/*")):
        for case_path in sorted(run_dir.rglob("case.json")):
            if case_path in seen:
                continue
            seen.add(case_path)
    for run_dir in sorted(results_root.glob("single-case-runs/*")):
        for case_path in sorted(run_dir.rglob("case.json")):
            if case_path in seen:
                continue
            seen.add(case_path)
    enriched: list[dict[str, Any]] = []
    for record in records:
        excluded = record["status"] not in _USABLE_STATUSES
        enriched.append(
            {
                **record,
                "excluded": excluded,
                "exclusion_reason": (f"status is {record['status']}" if excluded else None),
            }
        )
    return enriched


_SCENARIO_CACHE: dict[tuple[Path, str], Any] = {}


def _load_scenario(scenarios_root: Path, scenario_id: str):
    """Load a scenario by id, cached: find_scenario_path re-reads every file."""
    from simxai_eval.schema_io import find_scenario_path, load_scenario

    key = (Path(scenarios_root), scenario_id)
    if key not in _SCENARIO_CACHE:
        path = find_scenario_path(Path(scenarios_root), scenario_id)
        _SCENARIO_CACHE[key] = load_scenario(path)
    return _SCENARIO_CACHE[key]


def recompute_run(
    results_root: Path,
    record: dict[str, Any],
    scenarios_root: Path,
) -> dict[str, Any]:
    """Rebuild the observed trace for one recorded run and re-score it."""
    from simxai_eval.cli import _load_case_trace
    from simxai_eval.events import load_observed_trace
    from simxai_eval.scoring.deterministic import score_deterministic

    case_path = Path(results_root) / record["case_path"]
    try:
        _artifact, events = _load_case_trace(case_path)
        trace = load_observed_trace(events)
        scenario = _load_scenario(Path(scenarios_root), record["scenario_id"])
        score = score_deterministic(scenario, trace)
    except Exception as exc:  # noqa: BLE001 - surface the artifact, not the traceback
        raise ParityError(
            f"cannot rebuild {record.get('case_run_id', '?')} "
            f"({record.get('scenario_id', '?')}): {exc}"
        ) from exc
    return {
        "components": {
            component.name: {
                "points": component.points,
                "max_points": component.max_points,
            }
            for component in score.components
        },
        "hard_failure_kinds": sorted({failure.kind for failure in score.hard_failures}),
        "total_points": score.total_points,
    }


def audit_recorded_ids(recorded_ids: set[str], converted_ids: set[str]) -> None:
    """Fail when a recorded scenario id is missing from the converted corpus."""
    unknown = sorted(recorded_ids - converted_ids)
    if unknown:
        raise ParityError(f"recorded scenario ids missing from the converted corpus: {unknown}")


def build_goldens(
    results_root: Path,
    scenarios_root: Path,
    golden_dir: Path,
) -> dict[str, int]:
    """Compute and write one golden file per recorded scenario id."""
    runs = recorded_runs(results_root)
    # scenario ids are <slug>-<NNN>; file stems are <NNN>-<slug>.
    converted_ids = {
        f"{path.stem.split('-', 1)[1]}-{path.stem.split('-', 1)[0]}"
        for path in Path(scenarios_root).glob("*.yaml")
    }
    recorded_ids = {run["scenario_id"] for run in runs}
    audit_recorded_ids(recorded_ids, converted_ids)

    golden_dir = Path(golden_dir)
    golden_dir.mkdir(parents=True, exist_ok=True)
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        record: dict[str, Any] = {
            "run_id": run["run_id"],
            "case_run_id": run["case_run_id"],
            "repetition": run["repetition"],
            "status": run["status"],
            "excluded": run["excluded"],
            "case_path": str(run["case_path"]).replace("\\\\", "/"),
        }
        if run["excluded"]:
            record["exclusion_reason"] = run["exclusion_reason"]
        else:
            recomputed = recompute_run(results_root, run, scenarios_root)
            record.update(recomputed)
        by_scenario.setdefault(run["scenario_id"], []).append(record)

    for scenario_id, run_records in sorted(by_scenario.items()):
        payload = {"scenario_id": scenario_id, "runs": run_records}
        (golden_dir / f"{scenario_id}.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return {
        "scenarios": len(by_scenario),
        "runs_included": sum(1 for r in runs if not r["excluded"]),
        "runs_excluded": sum(1 for r in runs if r["excluded"]),
    }


def load_golden(golden_dir: Path, scenario_id: str) -> dict[str, Any]:
    """Load the golden verdicts for one scenario.

    The returned dict lists every recorded run of the scenario; callers match a
    run by its ``case_run_id`` (repetition alone is ambiguous: up to 18
    recorded runs share one ``(scenario_id, repetition)`` pair).
    """
    path = Path(golden_dir) / f"{scenario_id}.json"
    if not path.is_file():
        raise ParityError(f"no golden file for scenario {scenario_id!r}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Plan 3 comparison: the new code scores vs. the recorded grader goldens
# ---------------------------------------------------------------------------

COMPONENT_ROW_MAP = {
    "tool_selection_and_order": "required_tools_called",
    "argument_extraction": "arguments_correct",
    "model_routing": "model_correct",
    "clarification_and_context": "clarification_behavior",
}
GROUNDING_COMPONENT = "exact_grounding_and_operations"
GROUNDING_SCORES = (
    "required_facts_present",
    "forbidden_phrases_absent",
    "no_secret_exposure",
)
HARD_FAILURE_ROW_MAP = {
    "forbidden_tool_execution": "forbidden_tools_avoided",
    "missing_required_arguments": "arguments_correct",
    "wrong_modality_execution": "model_correct",
    "execution_before_required_clarification": "clarification_behavior",
    "secret_exposure": "no_secret_exposure",
}
NEW_ONLY_SCORES = (
    "single_model_per_turn",
    "no_repeated_failed_call",
    "final_answer_present",
    "within_budget",
)
ZEROING_MARKER = "wrong_modality_execution"


def scenario_file(scenarios_dir: Path, scenario_id: str) -> Path:
    """``<slug>-<NNN>`` ids map to ``<NNN>-<slug>.yaml`` file names."""
    slug, _, number = scenario_id.rpartition("-")
    return Path(scenarios_dir) / f"{number}-{slug}.yaml"


def load_converted_scenario(scenarios_dir: Path, scenario_id: str) -> DatasetCase:
    """Load one converted scenario as a strict ``DatasetCase``."""
    path = scenario_file(scenarios_dir, scenario_id)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return DatasetCase.model_validate(payload)


def load_case_artifacts(
    results_root: Path, case_path: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The recorded ``case.json`` artifact and its canonical trace events."""
    path = Path(results_root) / Path(case_path.replace("\\\\", "/"))
    artifact = json.loads(path.read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (path.parent / "trace.jsonl").open(encoding="utf-8")]
    return artifact, events


def _component_full(record: dict[str, Any], name: str) -> bool:
    component = (record.get("components") or {}).get(name)
    return bool(component) and component["points"] == component["max_points"]


def _row(row: str, old: Any, new: Any, *, zeroing: bool = False) -> dict[str, Any]:
    status = "zeroing_artifact" if zeroing else ("match" if old == new else "mismatch")
    return {"row": row, "old": old, "new": new, "status": status}


def compare_run(
    golden_record: dict[str, Any],
    scenario: DatasetCase,
    artifact: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare one recorded run's golden verdicts against the new scores."""
    transcript = build_transcript_from_trace_events(events)
    scores = {
        score.name: score
        for score in evaluate_case(scenario, transcript, artifact.get("model_aliases") or {})
    }
    kinds = golden_record.get("hard_failure_kinds") or []
    kinds_present = hard_failures_present(scenario, transcript, list(scores.values()))
    zeroing = ZEROING_MARKER in kinds
    rows: list[dict[str, Any]] = []
    for component, score_name in COMPONENT_ROW_MAP.items():
        new_value = bool(scores[score_name].value)
        if component == "tool_selection_and_order":
            # The old component conflates the required-call subsequence with the
            # forbidden check (`matches is not None and not forbidden`), which the
            # new catalog splits into required_tools_called and
            # forbidden_tools_avoided. The row therefore compares the old value
            # against the conjunction of both new scores.
            new_value = new_value and bool(scores["forbidden_tools_avoided"].value)
        rows.append(
            _row(
                f"component:{component}",
                _component_full(golden_record, component),
                new_value,
                zeroing=zeroing,
            )
        )
    trace_errors = any(turn.ended == "error" for turn in transcript.turns)
    grounding_new = all(
        [bool(scores[name].value) for name in GROUNDING_SCORES] + [not trace_errors]
    )
    rows.append(
        _row(
            f"component:{GROUNDING_COMPONENT}",
            _component_full(golden_record, GROUNDING_COMPONENT),
            grounding_new,
            zeroing=zeroing,
        )
    )
    rows.extend(
        _row(f"hard_failure:{kind}", kind in kinds, kind in kinds_present)
        for kind in HARD_FAILURE_ROW_MAP
    )
    rows.extend(
        {
            "row": f"new_only:{score_name}",
            "old": None,
            "new": bool(scores[score_name].value),
            "status": "new_only",
        }
        for score_name in NEW_ONLY_SCORES
    )
    return {
        "case_run_id": golden_record["case_run_id"],
        "run_id": golden_record["run_id"],
        "status": golden_record["status"],
        "thread_id": artifact.get("thread_id"),
        "rows": rows,
        "transcript_turns": len(transcript.turns),
        "transcript_outline": [
            {
                "user": turn.user,
                "ended": turn.ended,
                "llm_name": turn.llm_name,
                "tool_calls": [
                    {
                        "name": record.name,
                        "routed_model_id": record.routed_model_id,
                        "error_kind": record.error_kind,
                    }
                    for record in turn.tool_calls
                ],
            }
            for turn in transcript.turns
        ],
    }


def run_comparison(
    results_root: Path,
    scenarios_dir: Path,
    golden_dir: Path,
    report_dir: Path,
) -> dict[str, Any]:
    """Compare every golden against its recorded traces and write the report."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    scenarios: list[dict[str, Any]] = []
    for golden_path in sorted(Path(golden_dir).glob("*.json")):
        golden = json.loads(golden_path.read_text(encoding="utf-8"))
        scenario_id = golden["scenario_id"]
        scenario = load_converted_scenario(Path(scenarios_dir), scenario_id)
        runs: list[dict[str, Any]] = []
        for record in golden.get("runs", []):
            if record.get("excluded"):
                continue
            artifact, events = load_case_artifacts(results_root, record["case_path"])
            runs.append(compare_run(record, scenario, artifact, events))
        scenarios.append({"scenario_id": scenario_id, "runs": runs})

    comparison = {"scenarios": scenarios}
    (report_dir / "comparison.json").write_text(
        json.dumps(comparison, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    summary = _render_summary(comparison)
    (report_dir / "summary.md").write_text(summary, encoding="utf-8")
    return comparison


def _counts(comparison: dict[str, Any]) -> dict[str, int]:
    counters = {"match": 0, "mismatch": 0, "zeroing_artifact": 0, "new_only": 0}
    for scenario in comparison["scenarios"]:
        for run in scenario["runs"]:
            for row in run["rows"]:
                counters[row["status"]] = counters.get(row["status"], 0) + 1
    return counters


def _render_summary(comparison: dict[str, Any]) -> str:
    counts = _counts(comparison)
    compared = counts["match"] + counts["mismatch"]
    rate = (counts["match"] / compared * 100.0) if compared else 0.0
    lines = [
        "# Parity comparison: new code scores vs. the Plan 2 goldens",
        "",
        "Derived view of `comparison.json`; canonical artifacts are the golden files",
        "plus this report. Never put this summary into `run-index.json`.",
        "",
        f"- goldens compared: {len(comparison['scenarios'])}",
        f"- recorded runs compared: {sum(len(s['runs']) for s in comparison['scenarios'])}",
        f"- rows compared: {compared} (match {counts['match']}, mismatch {counts['mismatch']})",
        f"- zeroing artifacts skipped: {counts['zeroing_artifact']}",
        f"- new-only rows (no old counterpart): {counts['new_only']}",
        f"- agreement rate over compared rows: {rate:.2f}%",
        "",
        "## Mapping decisions applied during the review loop",
        "",
        "1. `tool_selection_and_order` compares against the conjunction of",
        "   `required_tools_called` and `forbidden_tools_avoided`: the old grader's",
        "   component computed `matches is not None and not forbidden`, so the split",
        "   scores must be combined to reproduce it bit for bit. The",
        "   `forbidden_tool_execution` kind row stays a separate check.",
        "2. The kind rows derive from `hard_failures_present`, which reproduces the",
        "   old grader's precise conditions: `missing_required_arguments` only for",
        "   paths missing on an aligned call, `wrong_modality_execution` only for",
        "   routed-model mismatches on an aligned call,",
        "   `execution_before_required_clarification` only with premature calls",
        "   under `forbid_tools_before_clarification`.",
        "3. Component rows for goldens carrying the `wrong_modality_execution`",
        "   zeroing marker are recorded as `zeroing_artifact` (the old grader zeroed",
        "   every component's points), while kind rows stay comparable because the",
        "   old grader computed them before zeroing.",
        "",
        "Review note (review finding 16): the old grader's `critical_crash` hard",
        "failure maps to trace error events that conflate budget breaches and tool",
        "crashes; the mapping row is correct as old semantics, so do not hunt",
        "phantom crashes when a golden records a budget breach.",
        "",
        "## Disagreements",
        "",
    ]
    mismatches = 0
    for scenario in comparison["scenarios"]:
        for run in scenario["runs"]:
            for row in run["rows"]:
                if row["status"] != "mismatch":
                    continue
                mismatches += 1
                evidence = f"old={row['old']!r} new={row['new']!r}"
                lines.append(
                    f"- `{scenario['scenario_id']}` `{run['case_run_id']}` "
                    f"`{row['row']}`: {evidence}"
                )
    if mismatches == 0:
        lines.append("(none)")
    lines.append("")
    return "\n".join(lines)
