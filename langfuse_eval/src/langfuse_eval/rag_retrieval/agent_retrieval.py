"""Offline scoring of agent retrieval: what the agent's searches put in front of the model.

Input per question is the search log of one turn: the searches in call order, each with its
ranked chunks as the retriever returned them (dicts with ``chunk_id``, ``source``, ``scope``,
``section``, ``page_start``, ``page_end``). The scorer never calls the agent, the store or an
LLM. Fusion here is evaluation only: the agent itself never merges its searches.

Rankings of one turn:

* ``first_search``: the first search alone (query rewriting without retrying).
* ``rrf``: the searches merged by Reciprocal Rank Fusion, k = 60 (the retriever's own k).
* ``appearance``: chunks in order of first appearance across the searches (robustness view).
* ``union``: the order-free set of chunks (robustness view; only Hit and Recall are defined).

Budget metrics cut the ranking to ``BUDGET`` (10) chunks. Full-context metrics use every
retrieved chunk, with no cutoff. A turn with no search, or whose searches returned nothing,
scores 0 on every metric. Unanswerable questions (no gold) get no retrieval metrics.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from langfuse_eval.rag_retrieval.metrics import (
    GoldSpan,
    RetrievedChunk,
    hit_at_k,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
)
from langfuse_eval.rag_retrieval.stats import Comparison, bootstrap_interval, compare_paired

RRF_K = 60
BUDGET = 10
ORDERED_RANKINGS = ("first_search", "rrf", "appearance")
ALL_RANKINGS = (*ORDERED_RANKINGS, "union")
BUDGET_METRICS = ("hit_at_10", "recall_at_10", "mrr_at_10", "ndcg_at_10")
FULL_METRICS = ("hit_full", "recall_full", "mrr_full", "ndcg_full")
UNION_METRICS = ("hit_full", "recall_full")
SEARCH_COUNT_BUCKETS = (0, 1, 2, 3)
"""Searches-per-turn buckets; the last bucket is "4 or more"."""


def chunk_key(chunk: Mapping[str, Any]) -> tuple:
    """Identity of a retrieved chunk: its chunk id, or the span it came from if it has none."""
    if chunk.get("chunk_id") is not None:
        return ("id", chunk["chunk_id"])
    return (
        "span",
        chunk.get("source"),
        chunk.get("page_start"),
        chunk.get("page_end"),
        chunk.get("section") or "",
    )


def rrf_merge(rankings: Sequence[Sequence[Mapping[str, Any]]], k: int = RRF_K) -> list[dict]:
    """Reciprocal Rank Fusion over ranked lists. Ties keep the order of first appearance."""
    scores: dict[tuple, float] = {}
    representative: dict[tuple, dict] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = chunk_key(chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            representative.setdefault(key, dict(chunk))
    order = sorted(scores, key=lambda key: -scores[key])
    return [representative[key] for key in order]


def appearance_merge(rankings: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict]:
    """Chunks in order of first appearance across the searches of one turn."""
    seen: set[tuple] = set()
    merged: list[dict] = []
    for ranking in rankings:
        for chunk in ranking:
            key = chunk_key(chunk)
            if key not in seen:
                seen.add(key)
                merged.append(dict(chunk))
    return merged


def union_chunks(rankings: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict]:
    """Every distinct chunk of the turn. The list order is arbitrary and the metrics ignore it."""
    return appearance_merge(rankings)


def _as_retrieved(chunk: Mapping[str, Any]) -> RetrievedChunk:
    return RetrievedChunk(
        source=str(chunk.get("source") or ""),
        scope=str(chunk.get("scope") or ""),
        section=str(chunk.get("section") or ""),
        page_start=chunk.get("page_start"),
        page_end=chunk.get("page_end"),
    )


def _ordered_metrics(chunks: Sequence[Mapping[str, Any]], gold: Sequence[GoldSpan]) -> dict:
    if not chunks:
        return dict.fromkeys(BUDGET_METRICS + FULL_METRICS, 0.0)
    retrieved = [_as_retrieved(chunk) for chunk in chunks]
    budget = retrieved[:BUDGET]
    full = len(retrieved)
    return {
        "hit_at_10": _value(hit_at_k(budget, gold, BUDGET)),
        "recall_at_10": _value(recall_at_k(budget, gold, BUDGET)),
        "mrr_at_10": _value(mean_reciprocal_rank(budget, gold)),
        "ndcg_at_10": _value(ndcg_at_k(budget, gold, BUDGET)),
        "hit_full": _value(hit_at_k(retrieved, gold, full)),
        "recall_full": _value(recall_at_k(retrieved, gold, full)),
        "mrr_full": _value(mean_reciprocal_rank(retrieved, gold)),
        "ndcg_full": _value(ndcg_at_k(retrieved, gold, full)),
    }


def _union_metrics(chunks: Sequence[Mapping[str, Any]], gold: Sequence[GoldSpan]) -> dict:
    if not chunks:
        return dict.fromkeys(UNION_METRICS, 0.0)
    retrieved = [_as_retrieved(chunk) for chunk in chunks]
    return {
        "hit_full": _value(hit_at_k(retrieved, gold, len(retrieved))),
        "recall_full": _value(recall_at_k(retrieved, gold, len(retrieved))),
    }


def _value(score: float | None) -> float:
    """A scored answerable question always has a number; None only for unanswerable ones."""
    if score is None:
        raise ValueError("retrieval metrics need gold spans")
    return float(score)


def score_question(record: Mapping[str, Any], gold: Sequence[GoldSpan]) -> dict | None:
    """Every ranking's metrics and the behaviour counts of one turn. None when unanswerable."""
    if not gold:
        return None
    searches = list(record.get("searches") or [])
    lists = [list(search.get("chunks") or []) for search in searches]
    first = lists[0] if lists else []
    scored: dict[str, Any] = {
        "searches": len(searches),
        "no_search": not searches,
        "search_errors": sum(1 for search in searches if search.get("error")),
        "chunks_total": sum(len(chunks) for chunks in lists),
        "chunks_unique": len({chunk_key(c) for chunks in lists for c in chunks}),
        "shown_total": sum(int(search.get("shown") or 0) for search in searches),
        "first_search": _ordered_metrics(first, gold),
        "rrf": _ordered_metrics(rrf_merge(lists), gold),
        "appearance": _ordered_metrics(appearance_merge(lists), gold),
        "union": _union_metrics(union_chunks(lists), gold),
    }
    return scored


def search_bucket(searches: int) -> str:
    """ "0", "1", "2", "3" or "4+" for the searches-per-turn distribution."""
    if searches > SEARCH_COUNT_BUCKETS[-1]:
        return f"{SEARCH_COUNT_BUCKETS[-1] + 1}+"
    return str(searches)


def _metrics_of(ranking: str) -> tuple[str, ...]:
    return UNION_METRICS if ranking == "union" else BUDGET_METRICS + FULL_METRICS


def summarise_rows(
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    gold: Mapping[str, Sequence[GoldSpan]],
    types: Mapping[str, str],
    only: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Per run: each ranking's metric intervals, the behaviour counts and the scored questions.

    ``runs`` maps a run name to its turn logs (one per question). ``only`` keeps the listed
    question ids (the verified sensitivity). Unanswerable questions are skipped.
    """
    summary: dict[str, dict[str, Any]] = {}
    for name, logs in runs.items():
        scored: dict[str, dict] = {}
        status: Counter = Counter()
        for log in logs:
            question_id = str(log["question_id"])
            if only is not None and question_id not in only:
                continue
            result = score_question(log, gold.get(question_id, []))
            if result is None:
                continue
            status[str(log.get("status", "ok"))] += 1
            scored[question_id] = result
        summary[name] = {
            "scored": scored,
            "rankings": {
                ranking: {
                    metric: bootstrap_interval([s[ranking][metric] for s in scored.values()])
                    for metric in _metrics_of(ranking)
                }
                for ranking in ALL_RANKINGS
            }
            if scored
            else {},
            "behaviour": _behaviour(scored, status),
            "by_type": _by_type(scored, types),
        }
    return summary


def _behaviour(scored: Mapping[str, Mapping[str, Any]], status: Mapping[str, int]) -> dict:
    if not scored:
        return {}
    rows = list(scored.values())
    dist = Counter(search_bucket(int(r["searches"])) for r in rows)
    return {
        "searches": bootstrap_interval([float(r["searches"]) for r in rows]),
        "no_search_rate": sum(1 for r in rows if r["no_search"]) / len(rows),
        "searches_dist": {b: dist.get(b, 0) for b in ("0", "1", "2", "3", "4+")},
        "chunks_total": bootstrap_interval([float(r["chunks_total"]) for r in rows]),
        "chunks_unique": bootstrap_interval([float(r["chunks_unique"]) for r in rows]),
        "shown_total": bootstrap_interval([float(r["shown_total"]) for r in rows]),
        "search_errors": sum(int(r["search_errors"]) for r in rows),
        "status": dict(status),
    }


def _by_type(scored: Mapping[str, Mapping[str, Any]], types: Mapping[str, str]) -> dict:
    result: dict[str, dict[str, float]] = {}
    for question_type in sorted({types.get(q, "") for q in scored} - {""}):
        ids = [q for q in scored if types.get(q) == question_type]
        result[question_type] = {
            "hit_at_10_rrf": sum(scored[q]["rrf"]["hit_at_10"] for q in ids) / len(ids),
            "recall_at_10_rrf": sum(scored[q]["rrf"]["recall_at_10"] for q in ids) / len(ids),
            "n": float(len(ids)),
        }
    return result


def paired_comparison(
    summary: Mapping[str, Any],
    first: tuple[str, str],
    second: tuple[str, str],
    metric: str,
) -> Comparison | None:
    """Second minus first, paired by question. ``first``/``second`` are (run, ranking)."""
    a_scored = summary[first[0]]["scored"]
    b_scored = summary[second[0]]["scored"]
    shared = [q for q in a_scored if q in b_scored]
    if not shared:
        return None
    return compare_paired(
        [a_scored[q][first[1]][metric] for q in shared],
        [b_scored[q][second[1]][metric] for q in shared],
    )
