"""Run summaries of agent search logs: intervals, paired differences and behaviour counts."""

import pytest

from langfuse_eval.rag_retrieval.agent_retrieval import summarise_rows
from langfuse_eval.rag_retrieval.metrics import GoldSpan


def chunk(chunk_id: int, page: int) -> dict:
    return {
        "chunk_id": chunk_id,
        "source": "a.md",
        "scope": "eval-vlm-structure",
        "section": "1 Intro",
        "page_start": page,
        "page_end": page,
    }


X = chunk(1, page=1)
Y = chunk(2, page=2)
GOLD_PAGE_2 = [GoldSpan(document="a.md", page_start=2, page_end=2)]


def _log(qid: str, searches: list[list[dict]], status: str = "ok") -> dict:
    return {
        "question_id": qid,
        "status": status,
        "searches": [
            {"query": f"{qid}-{i}", "chunks": chunks} for i, chunks in enumerate(searches)
        ],
    }


def test_summary_gives_means_paired_differences_and_behaviour_counts():
    gold = {"q1": GOLD_PAGE_2, "q2": GOLD_PAGE_2, "q3": GOLD_PAGE_2}
    types = {"q1": "factual", "q2": "factual", "q3": "table"}
    baseline = [_log("q1", [[X, Y]]), _log("q2", [[X]]), _log("q3", [[Y]])]
    agent = [_log("q1", [[Y]]), _log("q2", [[X], [Y]]), _log("q3", [])]

    summary = summarise_rows({"baseline": baseline, "agent": agent}, gold=gold, types=types)

    assert summary["baseline"]["rankings"]["first_search"]["hit_at_10"].mean == pytest.approx(2 / 3)
    assert summary["agent"]["rankings"]["rrf"]["hit_at_10"].mean == pytest.approx(2 / 3)
    assert summary["agent"]["behaviour"]["searches"].mean == pytest.approx(1.0)
    assert summary["agent"]["behaviour"]["no_search_rate"] == pytest.approx(1 / 3)
    assert summary["agent"]["behaviour"]["searches_dist"] == {
        "0": 1,
        "1": 1,
        "2": 1,
        "3": 0,
        "4+": 0,
    }
    assert summary["agent"]["behaviour"]["status"] == {"ok": 3}


def test_verified_subset_keeps_only_the_listed_questions():
    gold = {"q1": GOLD_PAGE_2, "q2": GOLD_PAGE_2}
    types = {"q1": "factual", "q2": "factual"}
    logs = [_log("q1", [[Y]]), _log("q2", [[X]])]

    summary = summarise_rows({"agent": logs}, gold=gold, types=types, only={"q1"})

    assert summary["agent"]["rankings"]["rrf"]["hit_at_10"].n == 1
    assert summary["agent"]["rankings"]["rrf"]["hit_at_10"].mean == pytest.approx(1.0)
