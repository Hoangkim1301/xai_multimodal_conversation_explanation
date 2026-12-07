"""Offline scoring of agent search logs: fusion, the three rankings and the behaviour counts.

Inputs are hand-built search logs, so nothing here needs the agent, the store or an LLM.
"""

import pytest

from langfuse_eval.rag_retrieval.agent_retrieval import (
    BUDGET,
    RRF_K,
    appearance_merge,
    chunk_key,
    rrf_merge,
    score_question,
    union_chunks,
)
from langfuse_eval.rag_retrieval.metrics import GoldSpan, RetrievedChunk, hit_at_k


def chunk(chunk_id: int, page: int, section: str = "1 Intro", source: str = "a.md") -> dict:
    return {
        "chunk_id": chunk_id,
        "source": source,
        "scope": "eval-vlm-structure",
        "section": section,
        "page_start": page,
        "page_end": page,
    }


X = chunk(1, page=1)
Y = chunk(2, page=2)
Z = chunk(3, page=3)
GOLD_PAGE_2 = [GoldSpan(document="a.md", page_start=2, page_end=2)]


def test_chunk_key_uses_the_chunk_id_and_falls_back_to_the_span():
    assert chunk_key(X) == chunk_key({**X, "section": "other"})
    no_id = {"source": "a.md", "page_start": 1, "page_end": 1, "section": "1 Intro"}
    assert chunk_key(no_id) == ("span", "a.md", 1, 1, "1 Intro")


def test_rrf_scores_a_chunk_seen_in_two_searches_above_one_seen_once():
    # x: rank 1 in A only -> 1/61. y: rank 2 in A and rank 1 in B -> 1/62 + 1/61. z: 1/62.
    merged = rrf_merge([[X, Y], [Y, Z]])

    assert [c["chunk_id"] for c in merged] == [2, 1, 3]
    assert RRF_K == 60


def test_rrf_dedupes_chunks_and_keeps_every_distinct_chunk():
    merged = rrf_merge([[X, Y], [Y, X], [Z]])

    assert sorted(c["chunk_id"] for c in merged) == [1, 2, 3]


def test_appearance_order_is_the_first_occurrence_across_searches():
    merged = appearance_merge([[X, Y], [Y, Z], [Z, X]])

    assert [c["chunk_id"] for c in merged] == [1, 2, 3]


def test_rrf_and_appearance_can_disagree_on_order():
    # Y is ranked second in both searches (1/62 + 1/62) and beats X, which is first in A only.
    searches = [[X, Y], [Z, Y]]

    rrf = [c["chunk_id"] for c in rrf_merge(searches)]
    appearance = [c["chunk_id"] for c in appearance_merge(searches)]

    assert appearance == [1, 2, 3]
    assert rrf == [2, 1, 3]


def test_union_is_the_set_of_chunks_in_any_search():
    assert {c["chunk_id"] for c in union_chunks([[X], [Y, Z], [Y]])} == {1, 2, 3}


def test_a_question_with_no_search_scores_zero_on_every_metric_and_counts_as_no_search():
    record = score_question({"question_id": "q", "searches": []}, GOLD_PAGE_2)

    assert record["searches"] == 0
    assert record["no_search"] is True
    assert record["first_search"]["hit_at_10"] == 0.0
    assert record["rrf"]["recall_at_10"] == 0.0
    assert record["union"]["hit_full"] == 0.0
    assert record["chunks_total"] == 0


def test_first_search_only_ignores_later_searches():
    record = score_question(
        {"searches": [{"query": "a", "chunks": [X]}, {"query": "b", "chunks": [Y]}]},
        GOLD_PAGE_2,
    )

    assert record["first_search"]["hit_at_10"] == 0.0
    assert record["rrf"]["hit_at_10"] == 1.0
    assert record["searches"] == 2
    assert record["no_search"] is False


def test_equal_budget_cuts_the_merged_list_to_ten_and_full_context_keeps_all():
    twelve = [chunk(100 + i, page=50 + i) for i in range(12)]
    record = score_question({"searches": [{"query": "a", "chunks": twelve}]}, GOLD_PAGE_2)

    assert BUDGET == 10
    assert record["rrf"]["mrr_at_10"] == 0.0
    assert record["rrf"]["hit_full"] == 0.0
    assert record["chunks_total"] == 12


def test_full_context_mrr_sees_a_hit_beyond_ten_but_the_budget_mrr_does_not():
    eleven = [chunk(100 + i, page=50 + i) for i in range(10)] + [chunk(7, page=2)]
    record = score_question({"searches": [{"query": "a", "chunks": eleven}]}, GOLD_PAGE_2)

    assert record["rrf"]["mrr_at_10"] == 0.0
    assert record["rrf"]["hit_full"] == 1.0
    assert record["rrf"]["mrr_full"] == pytest.approx(1 / 11)


def test_hit_and_recall_differ_when_only_one_of_two_gold_spans_is_covered():
    gold = [GoldSpan(document="a.md", page_start=2, page_end=2), GoldSpan("a.md", 9, 9)]
    record = score_question({"searches": [{"query": "a", "chunks": [Y]}]}, gold)

    assert record["first_search"]["hit_at_10"] == 1.0
    assert record["first_search"]["recall_at_10"] == pytest.approx(0.5)
    assert hit_at_k([RetrievedChunk("a.md", page_start=2, page_end=2)], gold, 10) == 1.0


def test_union_is_order_free_so_permuting_searches_does_not_change_it():
    forward = score_question({"searches": [{"chunks": [X]}, {"chunks": [Z, Y]}]}, GOLD_PAGE_2)
    backward = score_question({"searches": [{"chunks": [Z, Y]}, {"chunks": [X]}]}, GOLD_PAGE_2)

    assert forward["union"] == backward["union"]
    assert "mrr_full" not in forward["union"]
    assert "hit_at_10" not in forward["union"]


def test_a_failed_search_counts_as_a_search_and_adds_no_chunks():
    record = score_question(
        {"searches": [{"query": "a", "chunks": [], "error": "timed out"}, {"chunks": [Y]}]},
        GOLD_PAGE_2,
    )

    assert record["searches"] == 2
    assert record["chunks_total"] == 1
    assert record["first_search"]["hit_at_10"] == 0.0
    assert record["rrf"]["hit_at_10"] == 1.0
    assert record["search_errors"] == 1


def test_unanswerable_questions_get_no_retrieval_metrics():
    assert score_question({"searches": [{"chunks": [X]}]}, []) is None
