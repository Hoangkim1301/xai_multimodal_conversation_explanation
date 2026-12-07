"""Markdown for the agent-level retrieval evaluation (issue #259): rows, paired tests, behaviour."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from langfuse_eval.rag_retrieval.agent_retrieval import paired_comparison
from langfuse_eval.rag_retrieval.stats import Interval

BASELINE = "baseline"
AGENT = "agent"
BUDGET_ROWS = (
    ("Single query (hybrid, top 10)", BASELINE, "first_search"),
    ("Agent, first search", AGENT, "first_search"),
    ("Agent, merged (RRF, k=60)", AGENT, "rrf"),
    ("Agent, order of appearance", AGENT, "appearance"),
)
UNION_ROW = ("Agent, union (order-free)", AGENT, "union")
BUDGET_COLUMNS = ("hit_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10")
FULL_COLUMNS = ("hit_full", "recall_full", "mrr_full", "ndcg_full")
PAIRED_AGENT_RANKINGS = ("first_search", "rrf", "appearance", "union")
PAIRED_METRICS = {
    "first_search": ("hit_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10", *FULL_COLUMNS),
    "rrf": ("hit_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10", *FULL_COLUMNS),
    "appearance": ("hit_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10", *FULL_COLUMNS),
    "union": ("hit_full", "recall_full"),
}
SEARCH_BUCKETS = ("0", "1", "2", "3", "4+")
HEADER_STATEMENTS = (
    "**Verification.** 36 of 123 questions were checked against the PDFs by an LLM, not by a "
    "human. 28 of those 36 are answerable; the verified-only section is a sensitivity check.",
    "**MRR** in the budget table is MRR@10 (first hit within the top 10, else 0). The full-context "
    "table reports uncapped MRR and nDCG instead.",
    "**Recall@k** is the share of gold spans covered by the top k. **Hit@k** is whether at least "
    "one gold span is covered. They differ only on questions with several gold spans "
    "(multi_section and cross_document).",
    "**Rankings of the agent's searches are evaluation-only.** The agent never fuses its searches; "
    "RRF (k = 60), order of appearance and the order-free union are scored here from the log.",
    "**No search** is a miss: every metric of that turn is 0. Unanswerable questions are not "
    "scored.",
)


def _fmt(interval: Interval | None, digits: int = 3) -> str:
    if interval is None:
        return "-"
    return f"{interval.mean:.{digits}f} [{interval.low:.{digits}f}, {interval.high:.{digits}f}]"


def _cell(summary: Mapping[str, Any], run: str, ranking: str, metric: str) -> str:
    rankings = summary[run]["rankings"]
    if ranking not in rankings or metric not in rankings[ranking]:
        return "-"
    return _fmt(rankings[ranking][metric])


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def _budget_table(summary: Mapping[str, Any]) -> list[str]:
    rows = [
        [label] + [_cell(summary, run, ranking, m) for m in BUDGET_COLUMNS]
        for label, run, ranking in BUDGET_ROWS
    ]
    rows.append([UNION_ROW[0]] + ["-"] * len(BUDGET_COLUMNS))
    return _table(
        ["Ranking (equal budget, cut to 10)", "Hit@10", "Recall@10", "MRR@10", "nDCG@10"], rows
    )


def _full_table(summary: Mapping[str, Any]) -> list[str]:
    rows = []
    for label, run, ranking in (*BUDGET_ROWS, UNION_ROW):
        chunks = "-"
        if summary[run]["behaviour"]:
            chunks = _fmt(summary[run]["behaviour"]["chunks_total"], 1)
        cells = [_cell(summary, run, ranking, m) for m in FULL_COLUMNS]
        if ranking == "union":
            cells[2:] = ["-", "-"]
        rows.append([label, chunks, *cells])
    return _table(
        [
            "Ranking (full context, all retrieved)",
            "Chunks per turn",
            "Hit (any)",
            "Recall (all)",
            "MRR (uncapped)",
            "nDCG (uncapped)",
        ],
        rows,
    )


def _paired_rows(
    summary: Mapping[str, Any], metrics: tuple[str, ...] | None = None
) -> list[list[str]]:
    rows = []
    labels = {ranking: label for label, run, ranking in (*BUDGET_ROWS, UNION_ROW) if run == AGENT}
    for ranking in PAIRED_AGENT_RANKINGS:
        wanted = PAIRED_METRICS[ranking]
        for metric in [m for m in (metrics or wanted) if m in wanted]:
            result = paired_comparison(
                summary, (BASELINE, "first_search"), (AGENT, ranking), metric
            )
            if result is None:
                continue
            rows.append(
                [
                    labels[ranking],
                    metric,
                    f"{result.mean_diff:+.3f} [{result.low:+.3f}, {result.high:+.3f}]",
                    f"{result.p_value:.4f}",
                    str(result.n),
                ]
            )
    return rows


def _behaviour(summary: Mapping[str, Any]) -> list[str]:
    behaviour = summary[AGENT]["behaviour"]
    total = sum(behaviour["searches_dist"].values()) or 1
    counts = behaviour["searches_dist"]
    dist = ", ".join(f"{b}: {counts[b]} ({counts[b] / total:.0%})" for b in SEARCH_BUCKETS)
    single = summary[BASELINE]["behaviour"]
    rows = [
        ["Searches per turn, agent", _fmt(behaviour["searches"], 2)],
        ["Searches per turn, distribution", dist],
        ["No-search rate, agent (a miss)", f"{behaviour['no_search_rate']:.3f}"],
        ["Chunks retrieved per turn, agent", _fmt(behaviour["chunks_total"], 1)],
        ["Distinct chunks per turn, agent", _fmt(behaviour["chunks_unique"], 1)],
        ["Chunks shown to the model per turn, agent", _fmt(behaviour["shown_total"], 1)],
        ["Search errors (tool results that failed), agent", str(behaviour["search_errors"])],
        [
            "Turn status, agent",
            ", ".join(f"{k}: {v}" for k, v in sorted(behaviour["status"].items())),
        ],
        ["Chunks per query, single query", _fmt(single["chunks_total"], 1)],
    ]
    return _table(["Behaviour", "Value"], [[k, v] for k, v in rows])


def _by_type(summary: Mapping[str, Any]) -> list[str]:
    types = sorted(set(summary[AGENT]["by_type"]) | set(summary[BASELINE]["by_type"]))
    rows = []
    for question_type in types:
        base = summary[BASELINE]["by_type"].get(question_type, {})
        agent = summary[AGENT]["by_type"].get(question_type, {})
        rows.append(
            [
                question_type,
                str(int(agent.get("n", base.get("n", 0)))),
                f"{base.get('hit_at_10_rrf', float('nan')):.3f}",
                f"{agent.get('hit_at_10_rrf', float('nan')):.3f}",
                f"{base.get('recall_at_10_rrf', float('nan')):.3f}",
                f"{agent.get('recall_at_10_rrf', float('nan')):.3f}",
            ]
        )
    return _table(
        [
            "Type",
            "n",
            "Single Hit@10",
            "Agent merged Hit@10",
            "Single Recall@10",
            "Agent merged Recall@10",
        ],
        rows,
    )


def render(
    *,
    full: Mapping[str, Any],
    verified: Mapping[str, Any],
    settings: Mapping[str, str],
) -> str:
    """The whole results file. ``full`` and ``verified`` are ``summarise_rows`` outputs."""
    n_full = len(full[AGENT]["scored"])
    n_verified = len(verified[AGENT]["scored"])
    lines = [
        "# Agent-level retrieval evaluation (issue #259)",
        "",
        "Does the agent's document search, with the agent's own query rewriting and retrying, put "
        "more gold passages in front of the model than one query per question?",
        "",
        *[f"- {statement}" for statement in HEADER_STATEMENTS],
        "",
        "## Setup",
        "",
        *[f"- {key}: {value}" for key, value in settings.items()],
        f"- Questions: {n_full} answerable (of 123; the 12 unanswerable are not scored).",
        "- Intervals: 95% percentile bootstrap, 1000 resamples, seed 20261205. Paired differences "
        "are agent minus single query, with a sign-flip p-value (exact up to 16 questions).",
        "",
        "## 1. Equal budget (top 10 chunks)",
        "",
        *_budget_table(full),
        "",
        "## 2. Full context (every retrieved chunk)",
        "",
        *_full_table(full),
        "",
        "## 3. Paired comparison against the single query",
        "",
        *_table(
            ["Ranking", "Metric", "Diff [95% bootstrap]", "p", "n"],
            _paired_rows(full),
        ),
        "",
        "## 4. Agent behaviour",
        "",
        *_behaviour(full),
        "",
        "## 5. By question type (merged RRF, equal budget)",
        "",
        *_by_type(full),
        "",
        f"## 6. Verified-only sensitivity ({n_verified} answerable verified questions)",
        "",
        "LLM-checked, not human-checked. Wide intervals: this subset is small.",
        "",
        *_budget_table(verified),
        "",
        *_table(
            ["Ranking", "Metric", "Diff [95% bootstrap]", "p", "n"],
            _paired_rows(verified, metrics=("hit_at_10", "recall_at_10", "mrr_at_10")),
        ),
        "",
    ]
    return "\n".join(lines)
