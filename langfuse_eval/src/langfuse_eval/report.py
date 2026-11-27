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
    """SHA-256 of each judge prompt file, keyed by file name.

    ``README.md`` is the decision record, not a rubric; it changes with every
    entry and would otherwise always warn.
    """
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.glob("*.md"))
        if path.name != "README.md"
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
        name, digest = stripped.removeprefix("- rubric hash ").rsplit(":", 1)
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


# ``within_budget`` is deliberately not here: since 2026-11-25 it is an efficiency signal that the
# evaluator still emits, but it never decides pass/fail.
HARD_SCORES: tuple[str, ...] = (
    "model_correct",
    "single_model_per_turn",
    "required_tools_called",
    "forbidden_tools_avoided",
    "arguments_correct",
    "clarification_behavior",
    "final_answer_present",
    "answers_well_formed",
    "no_repeated_failed_call",
    "recovered_from_error",
    "required_facts_present",
    "forbidden_phrases_absent",
    "no_secret_exposure",
)

# The Plan 3 evaluator emits recovered_from_error only when a guard refusal
# occurred; its absence on a clean item means "not applicable", not "unknown".
# The report therefore excludes it from the default hard set (an explicit
# --hard list can still request it).
CONDITIONAL_HARD_SCORES: tuple[str, ...] = ("recovered_from_error",)


def default_hard_scores() -> tuple[str, ...]:
    """The Plan 3 hard scores minus the conditionally emitted ones."""
    return tuple(name for name in HARD_SCORES if name not in CONDITIONAL_HARD_SCORES)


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


def split_by_group(
    verdicts_by_model: Mapping[str, Mapping[str, str]], group_of_item: Mapping[str, str]
) -> dict[str, dict[str, tuple[int, int]]]:
    """Per model and group, ``(items that pass, items in the group)``.

    Items not in ``group_of_item`` are left out. Used to read ``self_correction`` separately
    for ``correct`` and ``hold`` cases: a model that never fixes errors and one that caves to
    every push look the same in one number.
    """
    result: dict[str, dict[str, tuple[int, int]]] = {}
    for model, verdicts in verdicts_by_model.items():
        counts: dict[str, list[int]] = {}
        for item, verdict in verdicts.items():
            group = group_of_item.get(item)
            if group is None:
                continue
            passed, total = counts.setdefault(group, [0, 0])
            counts[group] = [passed + (verdict == "pass"), total + 1]
        result[model] = {group: (p, t) for group, (p, t) in sorted(counts.items())}
    return result
