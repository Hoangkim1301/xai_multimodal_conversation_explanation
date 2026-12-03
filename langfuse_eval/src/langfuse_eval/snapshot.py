"""Export the latest stored run of every scenario to one local JSON file.

Langfuse keeps each experiment item's full transcript in ``output``. This module
copies the newest item per scenario (with its scores) to disk, so scores can be
recomputed or judges re-run later without running the agent again.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

SNAPSHOT_DIR = Path(__file__).resolve().parents[2] / "snapshots"


def _loads(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def scenario_ids(suites_dir: Path) -> set[str]:
    ids: set[str] = set()
    for path in suites_dir.glob("*.yaml"):
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        if manifest["name"] not in ("nightly", "release"):
            ids.update(manifest["scenario_ids"])
    return ids


def export_run(client: Any, run_name: str, out_path: Path) -> dict[str, Any]:
    """Export every item of one experiment run (all its scenarios) to ``out_path``.

    Same file layout as ``export_latest``, so ``rejudge --snapshot`` reads it unchanged.
    """
    from langfuse_eval.cli import _experiment_items_for_run, _scores_for_items
    from langfuse_eval.rejudge import has_transcript

    items = [i for i in _experiment_items_for_run(client, run_name) if i.experiment_item_id]
    scores = _scores_for_items(client, items)
    cases = {}
    for item in sorted(items, key=lambda i: i.experiment_item_id):
        key = item.experiment_item_id
        when = item.end_time or item.start_time
        cases[key] = {
            "run": run_name,
            "time": when.isoformat() if when else None,
            "trace_id": item.trace_id,
            "input": _loads(item.input),
            "output": _loads(item.output),
            "expected_output": _loads(item.expected_output),
            "metadata": _loads(item.metadata),
            "scores": {k: _loads(getattr(v, "value", v)) for k, v in scores.get(key, {}).items()},
        }
    snapshot = {
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "run": run_name,
        "no_transcript": sorted(key for key, case in cases.items() if not has_transcript(case)),
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1, default=str), "utf-8")
    return snapshot


def export_latest(
    client: Any, suites_dir: Path, out_path: Path, *, days: int = 30, model_prefix: str = ""
) -> dict[str, Any]:
    from langfuse_eval.cli import _experiment_items_for_run, _scores_for_items
    from langfuse_eval.rejudge import has_transcript

    wanted = scenario_ids(suites_dir)
    since = datetime.now(UTC) - timedelta(days=days)
    names: set[str] = set()
    cursor: str | None = None
    while True:
        page = client.api.experiments.list(from_start_time=since, cursor=cursor)
        names.update(getattr(e, "name", None) or getattr(e, "experiment_name", "") for e in page.data)
        cursor = getattr(getattr(page, "meta", None), "cursor", None)
        if not cursor or not page.data:
            break
    latest: dict[str, tuple[Any, Any, str]] = {}
    for name in sorted(n for n in names if n and n.startswith(model_prefix)):
        for item in _experiment_items_for_run(client, name):
            key = item.experiment_item_id
            when = item.end_time or item.start_time
            if key in wanted and (key not in latest or when > latest[key][0]):
                latest[key] = (when, item, name)
    scores = _scores_for_items(client, [entry[1] for entry in latest.values()])
    cases = {
        key: {
            "run": name,
            "time": when.isoformat(),
            "trace_id": item.trace_id,
            "input": _loads(item.input),
            "output": _loads(item.output),
            "expected_output": _loads(item.expected_output),
            "metadata": _loads(item.metadata),
            "scores": {k: _loads(getattr(v, "value", v)) for k, v in scores.get(key, {}).items()},
        }
        for key, (when, item, name) in sorted(latest.items())
    }
    snapshot = {
        "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scenarios_expected": len(wanted),
        "missing": sorted(wanted - set(cases)),
        "no_transcript": sorted(key for key, case in cases.items() if not has_transcript(case)),
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=1, default=str), "utf-8")
    return snapshot
