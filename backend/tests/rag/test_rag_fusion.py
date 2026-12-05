"""Reciprocal rank fusion: score = sum over rankings of 1 / (k + rank), rank starting at 1."""

import pytest

from src.rag.core.fusion import rrf_fuse
from src.rag.core.types import Chunk


def _chunk(name: str) -> Chunk:
    return Chunk(
        chunk_id=name,
        document_id="doc",
        text=name,
        source="doc.md",
        scope="global",
        start=0,
        end=len(name),
    )


def _ids(chunks: list[Chunk]) -> list[str]:
    return [chunk.chunk_id for chunk in chunks]


def test_a_single_ranking_comes_back_unchanged():
    ranking = [_chunk("a"), _chunk("b"), _chunk("c")]

    assert _ids(rrf_fuse([ranking], k=60, top_k=3)) == ["a", "b", "c"]


def test_documents_ranked_well_by_both_lists_beat_a_single_first_place():
    dense = [_chunk("a"), _chunk("b"), _chunk("c")]
    keyword = [_chunk("b"), _chunk("c"), _chunk("a")]

    # b: 1/62 + 1/61 = 0.03252, a: 1/61 + 1/63 = 0.03200, c: 1/63 + 1/62 = 0.03175
    assert _ids(rrf_fuse([dense, keyword], k=60, top_k=3)) == ["b", "a", "c"]


def test_the_k_constant_flattens_the_gap_between_first_and_second_place():
    dense = [_chunk("a"), _chunk("b")]
    keyword = [_chunk("b"), _chunk("a")]

    # With k=60 the two are tied at 1/61 + 1/62; the first list seen wins the tie.
    assert _ids(rrf_fuse([dense, keyword], k=60, top_k=2)) == ["a", "b"]


def test_a_document_missing_from_one_list_still_counts_from_the_other():
    dense = [_chunk("a"), _chunk("b")]
    keyword = [_chunk("c"), _chunk("b")]

    # b appears in both (1/62 + 1/62); a and c appear once each (1/61).
    assert _ids(rrf_fuse([dense, keyword], k=60, top_k=3))[0] == "b"


def test_top_k_truncates_the_fused_list():
    dense = [_chunk("a"), _chunk("b"), _chunk("c")]
    keyword = [_chunk("c"), _chunk("d"), _chunk("e")]

    assert len(rrf_fuse([dense, keyword], k=60, top_k=2)) == 2


def test_ranks_start_at_one_so_k_zero_is_defined():
    # With 0-based ranks the first place would divide by zero.
    assert _ids(rrf_fuse([[_chunk("a"), _chunk("b")]], k=0, top_k=2)) == ["a", "b"]


def test_a_chunk_listed_twice_in_one_ranking_counts_once():
    ranking = [_chunk("a"), _chunk("a"), _chunk("b")]

    # a counts once (1/61), so b (1/61 from the second list plus its own place) comes first.
    # Counting the repeated a again would give a 1/61 + 1/62 and put it first.
    assert _ids(rrf_fuse([ranking, [_chunk("b")]], k=60, top_k=2)) == ["b", "a"]


def test_empty_rankings_give_an_empty_result():
    assert rrf_fuse([[], []], k=60, top_k=5) == []


def test_a_negative_k_is_refused():
    with pytest.raises(ValueError):
        rrf_fuse([[_chunk("a")]], k=-1, top_k=1)
