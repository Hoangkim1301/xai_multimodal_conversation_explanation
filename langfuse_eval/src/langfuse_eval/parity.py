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
                "exclusion_reason": (
                    f"status is {record['status']}" if excluded else None
                ),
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
        "hard_failure_kinds": sorted(
            {failure.kind for failure in score.hard_failures}
        ),
        "total_points": score.total_points,
    }


def audit_recorded_ids(recorded_ids: set[str], converted_ids: set[str]) -> None:
    """Fail when a recorded scenario id is missing from the converted corpus."""
    unknown = sorted(recorded_ids - converted_ids)
    if unknown:
        raise ParityError(
            f"recorded scenario ids missing from the converted corpus: {unknown}"
        )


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
