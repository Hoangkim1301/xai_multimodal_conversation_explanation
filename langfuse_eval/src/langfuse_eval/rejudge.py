"""Score the stored runs of a snapshot again, without running the agent.

A snapshot case holds the input, the full transcript, the expected output and the old scores.
Every scorer takes those same fields, so re-judging is a loop over the cases. Nothing is
written to Langfuse; the result is a local JSON file.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

Evaluator = Callable[..., list[dict[str, Any]]]


def has_transcript(case: Mapping[str, Any]) -> bool:
    """True when the stored output holds at least one turn to score."""
    output = case.get("output")
    transcript = output.get("transcript") if isinstance(output, Mapping) else None
    return bool(isinstance(transcript, Mapping) and transcript.get("turns"))


def load_snapshot(path: Path) -> dict[str, Any]:
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("cases"), dict):
        raise ValueError(f"{path} is not a snapshot file (no 'cases' object)")
    return snapshot


def _label(value: Any) -> str:
    """One comparable string for a stored or new score value."""
    if isinstance(value, bool) or (isinstance(value, (int, float)) and value in (0, 1)):
        # Langfuse stores boolean scores as 1.0 / 0.0; the evaluators emit bool.
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(round(float(value), 6))
    return str(value).strip().lower()


def _majority(values: Sequence[Any]) -> Any:
    counts = Counter(_label(value) for value in values)
    top = counts.most_common(1)[0][0]
    return next(value for value in values if _label(value) == top)


def with_scenario_file_fallback(base: Evaluator) -> Evaluator:
    """Code-score evaluator that loads the scenario file when the snapshot has no metadata.

    Older snapshots store ``metadata: null`` and an old-format oracle, so the case cannot be
    rebuilt from them. The scenario id (the snapshot key) then selects the scenario file.
    """

    def evaluate(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        item_id = kwargs.get("item_id")
        if not metadata and item_id:
            return base(
                input={"id": item_id, "input": input},
                output=output,
                expected_output={},
                metadata={},
            )
        return base(input=input, output=output, expected_output=expected_output, metadata=metadata)

    return evaluate


def _score_one_case(
    item_id: str, case: Mapping[str, Any], evaluators: Mapping[str, Evaluator], repeat: int
) -> dict[str, dict[str, Any]]:
    values: dict[str, list[Any]] = {}
    comments: dict[str, str] = {}
    for _ in range(repeat):
        for label, evaluator in evaluators.items():
            try:
                scores = evaluator(
                    input=case.get("input"),
                    output=case.get("output"),
                    expected_output=case.get("expected_output"),
                    metadata=case.get("metadata"),
                    item_id=item_id,
                )
            except Exception as exc:  # noqa: BLE001 - an error is recorded, never a pass
                scores = [
                    {"name": label, "value": "error", "comment": f"{type(exc).__name__}: {exc}"}
                ]
            for score in scores:
                name = str(score["name"])
                values.setdefault(name, []).append(score.get("value"))
                comments[name] = str(score.get("comment") or "")
    return {
        name: {"value": _majority(vals), "values": vals, "comment": comments[name]}
        for name, vals in values.items()
    }


def agreement(
    cases: Mapping[str, Mapping[str, Any]], results: Mapping[str, Mapping[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Per score name: how many new values equal the ones stored in the snapshot."""
    table: dict[str, dict[str, Any]] = {}
    for item_id, scores in results.items():
        old_scores = cases[item_id].get("scores") or {}
        for name, entry in scores.items():
            row = table.setdefault(name, {"same": 0, "changed": 0, "new_only": 0, "changes": []})
            if name not in old_scores:
                row["new_only"] += 1
            elif _label(old_scores[name]) == _label(entry["value"]):
                row["same"] += 1
            else:
                row["changed"] += 1
                row["changes"].append(
                    {"id": item_id, "old": _label(old_scores[name]), "new": _label(entry["value"])}
                )
    return table


def rejudge(
    snapshot: Mapping[str, Any],
    evaluators: Mapping[str, Evaluator],
    *,
    ids: Sequence[str] | None = None,
    repeat: int = 1,
    workers: int = 4,
) -> dict[str, Any]:
    """Score the snapshot cases with ``evaluators`` (label -> evaluator callable).

    A case without a transcript is skipped. An evaluator that raises gives an ``error``
    value for that case and the run continues. ``repeat`` calls every evaluator that many
    times per case; the reported value is the majority, all values are kept.
    """
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    cases: Mapping[str, Mapping[str, Any]] = snapshot["cases"]
    wanted = list(ids) if ids else sorted(cases)
    unknown = [item_id for item_id in wanted if item_id not in cases]
    if unknown:
        raise ValueError(f"ids not in the snapshot: {unknown}")
    skipped = {
        item_id: "no transcript in the stored output"
        for item_id in wanted
        if not has_transcript(cases[item_id])
    }
    todo = [item_id for item_id in wanted if item_id not in skipped]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        scored = list(
            pool.map(lambda i: _score_one_case(i, cases[i], evaluators, repeat), todo)
        )
    results = dict(zip(todo, scored, strict=True))
    return {
        "rejudged_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repeat": repeat,
        "evaluators": list(evaluators),
        "cases": results,
        "skipped": skipped,
        "agreement": agreement(cases, results),
    }


def format_agreement(table: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = []
    for name in sorted(table):
        row = table[name]
        lines.append(
            f"{name}: same {row['same']}, changed {row['changed']}, "
            f"no stored score {row['new_only']}"
        )
        lines.extend(f"  {c['id']}: {c['old']} -> {c['new']}" for c in row["changes"])
    return lines
