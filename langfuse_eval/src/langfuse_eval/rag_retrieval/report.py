"""Read retrieval runs back from Langfuse, compare them, and render Markdown tables.

Per-question scores come from the experiment items of each run (the item's trace scores, the same
path the agent ``report`` uses). Intervals and paired tests are recomputed here from those
scores, so a table can be re-exported without rerunning anything.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from langfuse_eval.rag_retrieval.experiment import BY_TYPE_METRICS, CUTOFFS, TYPE_ORDER
from langfuse_eval.rag_retrieval.metrics import percentile
from langfuse_eval.rag_retrieval.questions import ITEM_ID_PREFIX
from langfuse_eval.rag_retrieval.stats import bootstrap_interval, compare_paired

Scores = Mapping[str, Mapping[str, float]]
"""Question id -> metric name -> value, for one run."""

IR_METRICS = (
    *(f"recall_at_{k}" for k in CUTOFFS),
    "mrr",
    *(f"ndcg_at_{k}" for k in CUTOFFS),
)
ALL_METRICS = (*IR_METRICS, "scope_leak", "query_latency_ms")
RUN_LEVEL = ("index_chunks", "index_text_bytes", "index_vector_bytes", "ingest_seconds")


def question_id(item_id: str) -> str:
    return item_id[len(ITEM_ID_PREFIX) :] if item_id.startswith(ITEM_ID_PREFIX) else item_id


def find_experiment(client: Any, run_name: str) -> Any:
    """The experiment of ``run_name``, searched over the last 30 days like the agent report."""
    since = datetime.now(UTC) - timedelta(days=30)
    cursor: str | None = None
    while True:
        page = client.api.experiments.list(from_start_time=since, cursor=cursor)
        for experiment in page.data:
            if experiment.name == run_name:
                return experiment
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            raise ValueError(f"no experiment named {run_name!r} in the last 30 days")


def fetch_run_scores(client: Any, run_name: str) -> dict[str, dict[str, float]]:
    """Per-question item scores of one run, keyed by question id."""
    from langfuse_eval.cli import _experiment_items_for_run, _scores_for_items

    items = _experiment_items_for_run(client, run_name)
    by_item = _scores_for_items(client, items)
    result: dict[str, dict[str, float]] = {}
    for item in items:
        scores = by_item.get(item.experiment_item_id, {})
        numeric = {
            name: float(value)
            for name, value in scores.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        result[question_id(item.experiment_item_id)] = numeric
    return result


def fetch_run_level(client: Any, run_name: str) -> dict[str, float]:
    """Run-level scores (ingest and index statistics) written on the dataset run."""
    experiment = find_experiment(client, run_name)
    values: dict[str, float] = {}
    cursor: str | None = None
    while True:
        page = client.api.scores.get_many(experiment_id=experiment.id, limit=100, cursor=cursor)
        for score in page.data:
            if getattr(score, "trace_id", None) is None and isinstance(score.value, (int, float)):
                values.setdefault(score.name, float(score.value))
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            return values


def restrict_to(runs: Mapping[str, Scores], question_ids: set[str]) -> dict[str, Scores]:
    """Each run without the questions outside ``question_ids`` (a sensitivity subset)."""
    return {
        name: {q: scores for q, scores in scores_by_question.items() if q in question_ids}
        for name, scores_by_question in runs.items()
    }


def _values(scores: Scores, metric: str, questions: Sequence[str] | None = None) -> list[float]:
    ids = questions if questions is not None else list(scores)
    return [scores[q][metric] for q in ids if q in scores and metric in scores[q]]


def summarise(
    scores: Scores, metric: str, types: Mapping[str, str], question_type: str | None = None
) -> tuple[float, float, float, int] | None:
    """Mean and 95% bootstrap interval of ``metric``; optionally only one question type."""
    ids = [q for q in scores if question_type is None or types.get(q) == question_type]
    values = _values(scores, metric, ids)
    if not values:
        return None
    interval = bootstrap_interval(values)
    return interval.mean, interval.low, interval.high, interval.n


def compare(
    first: Scores, second: Scores, metric: str
) -> tuple[float, float, float, float, int] | None:
    """Second minus first on the questions both runs scored for ``metric``."""
    shared = [q for q in first if q in second and metric in first[q] and metric in second[q]]
    if not shared:
        return None
    result = compare_paired([first[q][metric] for q in shared], [second[q][metric] for q in shared])
    return result.mean_diff, result.low, result.high, result.p_value, result.n


def _cell(stats: tuple[float, float, float, int] | None, digits: int = 3) -> str:
    if stats is None:
        return "-"
    mean, low, high, _ = stats
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def _latency_cell(scores: Scores) -> str:
    values = _values(scores, "query_latency_ms")
    if not values:
        return "-"
    mean = sum(values) / len(values)
    return f"{mean:.1f} (p50 {percentile(values, 0.5):.1f}, p95 {percentile(values, 0.95):.1f})"


def markdown_report(
    runs: Mapping[str, Scores],
    *,
    types: Mapping[str, str],
    run_level: Mapping[str, Mapping[str, float]] | None = None,
    subset: str | None = None,
) -> str:
    """Markdown for a run set: mean and 95% bootstrap interval per metric, by type, paired tests.

    With exactly two runs a comparison section follows (second minus first, paired by question).
    ``subset`` is a line that says which questions the numbers cover (for example the verified set).
    """
    names = list(runs)
    lines = ["## Retrieval runs", ""]
    if subset:
        lines.extend([subset, ""])
    lines.append("| Metric | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for metric in ALL_METRICS:
        if metric == "query_latency_ms":
            cells = [_latency_cell(runs[name]) for name in names]
        else:
            cells = [_cell(summarise(runs[name], metric, types)) for name in names]
        lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Cells are mean [95% bootstrap interval], over answerable questions for IR metrics.",
            "",
        ]
    )

    for metric in BY_TYPE_METRICS:
        lines.append(f"### {metric} by question type")
        lines.append("")
        lines.append("| Type | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
        for question_type in TYPE_ORDER:
            if question_type == "unanswerable":
                continue
            cells = [_cell(summarise(runs[n], metric, types, question_type)) for n in names]
            lines.append(f"| {question_type} | " + " | ".join(cells) + " |")
        lines.append("")

    if run_level:
        lines.extend(
            ["### Ingest and index statistics", "", "| Statistic | " + " | ".join(names) + " |"]
        )
        lines.append("|---|" + "---|" * len(names))
        for key in RUN_LEVEL:
            cells = [
                f"{run_level[n][key]:.3f}" if key in run_level.get(n, {}) else "-" for n in names
            ]
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")

    if len(names) == 2:
        first, second = names
        lines.extend(
            [
                f"### Paired comparison: {second} minus {first}",
                "",
                "| Metric | Mean diff [95% bootstrap] | p (sign-flip) | n |",
                "|---|---|---|---|",
            ]
        )
        for metric in IR_METRICS + ("scope_leak",):
            result = compare(runs[first], runs[second], metric)
            if result is None:
                continue
            diff, low, high, p_value, n = result
            lines.append(
                f"| {metric} | {diff:+.3f} [{low:+.3f}, {high:+.3f}] | {p_value:.4f} | {n} |"
            )
        lines.append("")
    return "\n".join(lines)
