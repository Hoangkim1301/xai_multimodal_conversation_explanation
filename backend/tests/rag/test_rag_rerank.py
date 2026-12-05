"""Reranking core: pool size, timeout-bounded reranking, skip on failure, score parsing."""

import logging
import time

import pytest

from src.rag.core import rerank as core
from src.rag.core.rerank import (
    RerankerError,
    RerankerUnavailable,
    order_by_scores,
    parse_llm_scores,
    rerank_mode,
    rerank_pool,
    retrieve_reranked,
    scores_from_rerank_results,
    scoring_prompt,
)
from src.rag.core.types import Chunk


def _chunk(name: str, text: str = "") -> Chunk:
    return Chunk(
        chunk_id=name,
        document_id=name,
        text=text or name,
        source=f"{name}.md",
        scope="global",
        start=0,
        end=len(text or name),
    )


class ReverseReranker:
    """Reverses the candidate order and records what it was asked."""

    def __init__(self):
        self.seen: list[list[str]] = []

    def rerank(self, query, docs):
        self.seen.append([d.chunk_id for d in docs])
        return list(reversed(docs))


def _fetch_of(chunks):
    calls = []

    def fetch(top_k):
        calls.append(top_k)
        return chunks[:top_k]

    fetch.calls = calls
    return fetch


def test_pool_is_four_times_top_k_with_a_floor_of_twenty():
    assert rerank_pool(2) == 20
    assert rerank_pool(5) == 20
    assert rerank_pool(10) == 40


def test_reranked_order_is_kept_and_cut_to_top_k():
    docs = [_chunk(f"c{i}") for i in range(6)]
    reranker = ReverseReranker()
    fetch = _fetch_of(docs)

    outcome = retrieve_reranked(
        fetch=fetch, build=lambda: reranker, query="q", top_k=2, timeout_s=5
    )

    assert fetch.calls == [rerank_pool(2)]
    assert [c.chunk_id for c in outcome.chunks] == ["c5", "c4"]
    assert outcome.skipped == ""


def test_a_failing_reranker_is_skipped_and_keeps_the_retrieved_order():
    class Broken:
        def rerank(self, query, docs):
            raise ConnectionError("connection refused")

    docs = [_chunk("a"), _chunk("b"), _chunk("c")]

    outcome = retrieve_reranked(
        fetch=_fetch_of(docs), build=Broken, query="q", top_k=2, timeout_s=5
    )

    assert [c.chunk_id for c in outcome.chunks] == ["a", "b"]
    assert "ConnectionError: connection refused" in outcome.skipped


def test_a_reranker_that_cannot_be_built_is_skipped_with_its_reason():
    def build():
        raise RerankerUnavailable("no reranker endpoint")

    docs = [_chunk("a"), _chunk("b")]

    outcome = retrieve_reranked(fetch=_fetch_of(docs), build=build, query="q", top_k=1, timeout_s=5)

    assert [c.chunk_id for c in outcome.chunks] == ["a"]
    assert outcome.skipped == "no reranker endpoint"


def test_a_reranker_that_runs_past_the_timeout_is_skipped():
    class Slow:
        def rerank(self, query, docs):
            time.sleep(2)
            return docs

    outcome = retrieve_reranked(
        fetch=_fetch_of([_chunk("a"), _chunk("b")]),
        build=Slow,
        query="q",
        top_k=1,
        timeout_s=0.05,
    )

    assert [c.chunk_id for c in outcome.chunks] == ["a"]
    assert outcome.skipped == "timed out after 0.05 s"


def test_a_reranker_that_invents_a_document_is_skipped():
    class Inventing:
        def rerank(self, query, docs):
            return [_chunk("made-up")]

    outcome = retrieve_reranked(
        fetch=_fetch_of([_chunk("a")]), build=Inventing, query="q", top_k=1, timeout_s=5
    )

    assert [c.chunk_id for c in outcome.chunks] == ["a"]
    assert "not candidates" in outcome.skipped


def test_no_candidates_means_no_reranker_call():
    class Never:
        def rerank(self, query, docs):
            raise AssertionError("must not be called without candidates")

    outcome = retrieve_reranked(fetch=_fetch_of([]), build=Never, query="q", top_k=3, timeout_s=5)

    assert outcome.chunks == []


def test_a_skip_is_logged_once_per_reason(caplog, monkeypatch):
    monkeypatch.setattr(core, "_logged_reasons", set())

    class Broken:
        def rerank(self, query, docs):
            raise ConnectionError("refused")

    with caplog.at_level(logging.WARNING, logger=core.logger.name):
        for _ in range(3):
            retrieve_reranked(
                fetch=_fetch_of([_chunk("a")]), build=Broken, query="q", top_k=1, timeout_s=5
            )

    assert sum("RAG rerank skipped" in r.message for r in caplog.records) == 1


def test_mode_label_names_the_reranker_or_the_skip_reason():
    ran = core.RerankOutcome(chunks=[])
    skipped = core.RerankOutcome(chunks=[], skipped="timed out after 5 s")

    assert rerank_mode("hybrid", "endpoint", ran) == "hybrid, reranked by endpoint"
    assert rerank_mode("hybrid", "endpoint", skipped) == (
        "hybrid, rerank skipped: timed out after 5 s"
    )


def test_order_by_scores_sorts_best_first_and_keeps_ties_in_input_order():
    docs = [_chunk("a"), _chunk("b"), _chunk("c")]

    ordered = order_by_scores(docs, [0.5, 0.9, 0.5])

    assert [c.chunk_id for c in ordered] == ["b", "a", "c"]


def test_order_by_scores_rejects_a_score_count_that_does_not_match():
    with pytest.raises(RerankerError):
        order_by_scores([_chunk("a"), _chunk("b")], [0.1])


def test_cohere_results_are_read_by_index_not_by_position():
    payload = {
        "results": [
            {"index": 2, "relevance_score": 0.1, "document": {"text": "x"}},
            {"index": 0, "relevance_score": 0.9},
            {"index": 1, "relevance_score": 0.4},
        ]
    }

    assert scores_from_rerank_results(payload, 3) == [0.9, 0.4, 0.1]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": "nope"},
        {"results": [{"index": 0, "relevance_score": 0.5}]},  # one of two scored
        {"results": [{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.2}]},
        {"results": [{"index": 5, "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.2}]},
        {"results": [{"index": 0, "relevance_score": True}, {"index": 1, "relevance_score": 0.2}]},
        {"results": [{"index": "0", "relevance_score": 0.5}, {"index": 1, "relevance_score": 0.2}]},
    ],
)
def test_a_malformed_rerank_response_is_rejected(payload):
    with pytest.raises(RerankerError):
        scores_from_rerank_results(payload, 2)


def test_llm_scores_are_parsed_even_inside_a_code_fence():
    reply = 'Here you go:\n```json\n{"scores": [3, 9.5, 0]}\n```'

    assert parse_llm_scores(reply, 3) == [3.0, 9.5, 0.0]


@pytest.mark.parametrize(
    "reply",
    [
        "no json at all",
        "{not json}",
        '{"scores": [1, 2]}',  # wrong count
        '{"scores": [1, "high", 3]}',
        '{"ranking": [1, 2, 3]}',
    ],
)
def test_a_bad_llm_reply_is_rejected(reply):
    with pytest.raises(RerankerError):
        parse_llm_scores(reply, 3)


def test_the_llm_prompt_numbers_each_passage_and_bounds_its_length():
    docs = [_chunk("a", "short passage"), _chunk("b", "x" * 5000)]

    prompt = scoring_prompt("what is shap?", docs)

    assert "Question: what is shap?" in prompt
    assert "[0] short passage" in prompt
    assert "[1] " + "x" * core.LLM_PASSAGE_CHARS in prompt
    assert "x" * (core.LLM_PASSAGE_CHARS + 1) not in prompt
