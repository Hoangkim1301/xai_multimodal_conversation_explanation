"""Verdict normalization and pass^k over repeated runs: what Langfuse does not compute.

Langfuse stores one experiment per run name and compares runs side by side. It does
not aggregate a pass across repeated runs, so this module does, from the scores.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


def normalize_verdict(value: Any) -> bool | None:
    """Map a judge or code score to True, False, or None (not a usable verdict)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
    return None


def pass_by_item(
    scores: Mapping[str, Mapping[str, Any]], hard_scores: Sequence[str]
) -> dict[str, bool | None]:
    """True when every hard score normalizes to True, False when any is False, else None."""
    result: dict[str, bool | None] = {}
    for item_id, values in scores.items():
        verdicts = [normalize_verdict(values.get(name)) for name in hard_scores]
        if any(verdict is None for verdict in verdicts):
            result[item_id] = None if not any(v is False for v in verdicts) else False
        else:
            result[item_id] = all(verdicts)
    return result


def pass_pow_k(per_run: Sequence[Mapping[str, bool | None]]) -> dict[str, str]:
    """Per item: 'pass' when every run passed, 'fail' when any run failed, else 'missing'."""
    items: set[str] = set()
    for run in per_run:
        items.update(run.keys())
    verdict: dict[str, str] = {}
    for item_id in sorted(items):
        values = [run.get(item_id) for run in per_run]
        if any(value is False for value in values):
            verdict[item_id] = "fail"
        elif any(value is None for value in values):
            verdict[item_id] = "missing"
        else:
            verdict[item_id] = "pass"
    return verdict


def rubric_hashes(directory: Path) -> dict[str, str]:
    """SHA-256 of each judge prompt file, keyed by file name."""
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.md"))
    }


def rubric_change_warnings(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    """One warning per judge prompt whose hash differs between two runs."""
    return [
        f"judge prompt changed between runs: {name}"
        for name in sorted(set(before) | set(after))
        if before.get(name) != after.get(name)
    ]


def rubric_hashes_from_text(text: str) -> dict[str, str]:
    """Parse the recorded rubric hashes out of the judges README.

    The README records one line per judge prompt in the form
    ``- rubric hash <file name>: <sha256 hex>``.
    """
    hashes: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("- rubric hash "):
            continue
        _, remainder = stripped.removeprefix("- rubric hash ").split(":", 1)
        name, digest = remainder.rsplit(":", 1) if ":" in remainder else (remainder, "")
        name = name.strip()
        digest = digest.strip()
        if name and digest:
            hashes[name] = digest
    return hashes


def fetch_all_scores(get_page: Callable[[str | None], dict]) -> list[dict]:
    """Follow the v3 scores cursor until the server returns no further cursor."""
    rows: list[dict] = []
    cursor: str | None = None
    while True:
        page = get_page(cursor)
        rows.extend(page.get("data") or [])
        cursor = (page.get("meta") or {}).get("cursor")
        if not cursor:
            return rows


HARD_SCORES: tuple[str, ...] = (
    "model_correct",
    "single_model_per_turn",
    "required_tools_called",
    "forbidden_tools_avoided",
    "arguments_correct",
    "clarification_behavior",
    "final_answer_present",
    "no_repeated_failed_call",
    "within_budget",
    "recovered_from_error",
    "required_facts_present",
    "forbidden_phrases_absent",
    "no_secret_exposure",
)


def model_of_run(run_name: str) -> str:
    """Run names are '{model}__{stamp}__r{i}'; the model is everything before the last two parts."""
    model, _stamp, _repetition = run_name.rsplit("__", 2)
    return model


def group_runs_by_model(run_names: Sequence[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name in run_names:
        groups.setdefault(model_of_run(name), []).append(name)
    return groups


def compare_models(verdicts_by_model: Mapping[str, Mapping[str, str]]) -> list[dict[str, str]]:
    """One row per item; each model is a column, and an absent model verdict is 'missing'."""
    models = sorted(verdicts_by_model)
    items = sorted({item for verdicts in verdicts_by_model.values() for item in verdicts})
    return [
        {"item": item, **{m: verdicts_by_model[m].get(item, "missing") for m in models}}
        for item in items
    ]
