"""Retrieval metrics and statistics on hand-computed inputs."""

import math

import pytest

from langfuse_eval.rag_retrieval.metrics import (
    GoldSpan,
    RetrievedChunk,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    recall_at_k,
    scope_leak_fraction,
    section_under,
    span_matches,
)
from langfuse_eval.rag_retrieval.stats import (
    bootstrap_interval,
    compare_paired,
    sign_flip_p_value,
)

PAGE_G = GoldSpan(document="a.md", page_start=2, page_end=2)
SECTION_G = GoldSpan(document="a.md", section_prefix="2 Calibration")
GOLD = [PAGE_G, SECTION_G]

C_INTRO = RetrievedChunk(source="a.md", section="1 Intro", page_start=1, page_end=1)
C_CALIB = RetrievedChunk(
    source="a.md", section="2 Calibration > 2.1 Warm-up", page_start=2, page_end=2
)
C_OTHER_DOC = RetrievedChunk(source="b.md", section="2 Calibration", page_start=2, page_end=2)
C_DUP = RetrievedChunk(source="a.md", section="", page_start=2, page_end=2)


def test_a_page_span_matches_on_overlapping_pages_only():
    assert span_matches(C_CALIB, PAGE_G)
    assert not span_matches(C_INTRO, PAGE_G)


def test_a_chunk_spanning_pages_overlaps_a_page_span_it_touches():
    spanning = RetrievedChunk(source="a.md", section="", page_start=1, page_end=3)

    assert span_matches(spanning, PAGE_G)


def test_a_section_span_matches_its_subsections_but_not_a_longer_sibling_name():
    assert section_under("2 Calibration > 2.1 Warm-up", "2 Calibration")
    assert section_under("2 Calibration", "2 Calibration")
    assert not section_under("2 Calibrations overview", "2 Calibration")
    assert span_matches(C_CALIB, SECTION_G)


def test_a_different_document_never_matches():
    assert not span_matches(C_OTHER_DOC, PAGE_G)
    assert not span_matches(C_OTHER_DOC, SECTION_G)


def test_recall_at_k_is_the_share_of_gold_spans_covered_by_the_top_k():
    retrieved = [C_INTRO, C_CALIB, C_OTHER_DOC]

    assert recall_at_k(retrieved, GOLD, 1) == 0.0
    assert recall_at_k(retrieved, GOLD, 2) == 1.0  # C_CALIB covers both spans
    assert recall_at_k(retrieved, GOLD, 3) == 1.0


def test_recall_counts_a_span_once_even_if_two_chunks_cover_it():
    partial = [C_CALIB, C_DUP]

    assert recall_at_k(partial, [PAGE_G], 2) == 1.0
    assert recall_at_k([C_INTRO, C_CALIB], [SECTION_G, GoldSpan("a.md", 9, 9)], 2) == 0.5


def test_mrr_is_one_over_the_rank_of_the_first_hit():
    assert mean_reciprocal_rank([C_INTRO, C_CALIB], GOLD) == 0.5
    assert mean_reciprocal_rank([C_CALIB], GOLD) == 1.0
    assert mean_reciprocal_rank([C_INTRO, C_OTHER_DOC], GOLD) == 0.0


def test_ndcg_at_3_uses_novelty_relevance_and_the_ideal_for_two_spans():
    # Relevance by rank: [no, yes (covers both spans), no]. Ideal: two relevant chunks.
    discount = 1 / math.log2(3)
    expected = discount / (1 + discount)

    assert ndcg_at_k([C_INTRO, C_CALIB, C_OTHER_DOC], GOLD, 3) == pytest.approx(expected)


def test_ndcg_at_2_counts_a_duplicate_chunk_once_so_it_never_exceeds_one():
    single = [GoldSpan("a.md", 2, 2)]

    assert ndcg_at_k([C_CALIB, C_DUP], single, 2) == pytest.approx(1.0)
    discount = 1 / math.log2(3)
    assert ndcg_at_k([C_CALIB, C_DUP], GOLD, 2) == pytest.approx(1 / (1 + discount))


def test_ndcg_at_1_is_one_when_the_top_chunk_is_the_best_possible_for_k():
    assert ndcg_at_k([C_CALIB], GOLD, 1) == pytest.approx(1.0)


def test_unanswerable_questions_have_no_retrieval_metrics():
    assert recall_at_k([C_CALIB], [], 5) is None
    assert mean_reciprocal_rank([C_CALIB], []) is None
    assert ndcg_at_k([C_CALIB], [], 5) is None


def test_scope_leak_is_the_share_of_chunks_outside_the_allowed_labels():
    chunks = [
        RetrievedChunk(source="a.md", scope="global"),
        RetrievedChunk(source="a.md", scope="eval-x"),
        RetrievedChunk(source="d.md", scope="decoy"),
    ]

    assert scope_leak_fraction(chunks, ["global", "eval-x"]) == pytest.approx(1 / 3)
    assert scope_leak_fraction([], ["global"]) is None


def test_percentile_interpolates_between_neighbours():
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert percentile([7.0], 0.95) == 7.0


def test_bootstrap_of_constant_scores_is_a_zero_width_interval():
    interval = bootstrap_interval([0.5] * 10)

    assert (interval.mean, interval.low, interval.high) == (0.5, 0.5, 0.5)


def test_bootstrap_is_seeded_and_covers_the_mean():
    values = [0.0, 1.0, 1.0, 0.5, 0.0, 1.0]

    first = bootstrap_interval(values)
    second = bootstrap_interval(values)

    assert first == second
    assert first.low <= first.mean <= first.high
    assert first.n == 6


def test_bootstrap_of_two_extreme_scores_spans_zero_to_one():
    # Resample means are 0, 0.5 or 1; with 1000 resamples the 2.5th and 97.5th percentiles
    # are the extremes.
    interval = bootstrap_interval([0.0, 1.0])

    assert interval.low == 0.0
    assert interval.high == 1.0


def test_exact_sign_flip_for_five_equal_positive_differences():
    # Only "all plus" and "all minus" reach |mean| = 1 among 2**5 sign patterns.
    p_value, method = sign_flip_p_value([1.0] * 5)

    assert p_value == pytest.approx(2 / 32)
    assert method == "exact"


def test_exact_sign_flip_for_four_equal_differences_of_two():
    p_value, _ = sign_flip_p_value([2.0, 2.0, 2.0, 2.0])

    assert p_value == pytest.approx(2 / 16)


def test_a_zero_mean_difference_has_p_value_one():
    p_value, _ = sign_flip_p_value([1.0, -1.0])

    assert p_value == 1.0


def test_monte_carlo_sign_flip_is_used_above_the_exact_limit_and_is_small_for_consistent_gains():
    p_value, method = sign_flip_p_value([1.0] * 20, permutations=1000)

    assert method == "monte_carlo"
    assert p_value == pytest.approx(1 / 1001)


def test_compare_paired_reports_the_second_minus_first_difference():
    comparison = compare_paired([0.5, 0.5, 0.5], [1.0, 1.0, 1.0])

    assert comparison.mean_diff == pytest.approx(0.5)
    assert comparison.low == pytest.approx(0.5)
    assert comparison.high == pytest.approx(0.5)
    assert comparison.p_value == pytest.approx(2 / 8)
    assert comparison.n == 3


def test_compare_paired_refuses_unaligned_runs():
    with pytest.raises(ValueError, match="equal-length"):
        compare_paired([0.1, 0.2], [0.1])
