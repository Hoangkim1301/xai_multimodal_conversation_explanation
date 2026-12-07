"""Retrieval metrics over gold page and section spans (pure functions, no I/O).

A gold span is a document plus a page range and/or a section prefix. A retrieved chunk matches a
span when it comes from the same document and either its page range overlaps the span's pages or
its section path sits under the span's section prefix. Chunkers that split differently are
therefore scored on the same ground truth: nothing refers to chunk ids.

Relevance for ranking is novelty-based: a chunk is relevant at its rank when it covers a gold span
no earlier chunk covered. That keeps nDCG at or below 1 when two chunks cover one span, and makes
Recall@k the share of gold spans covered in the top k.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class GoldSpan:
    document: str
    page_start: int | None = None
    page_end: int | None = None
    section_prefix: str | None = None

    def pages(self) -> tuple[int, int] | None:
        if self.page_start is None:
            return None
        return self.page_start, self.page_end if self.page_end is not None else self.page_start


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    scope: str = ""
    section: str = ""
    page_start: int | None = None
    page_end: int | None = None

    def pages(self) -> tuple[int, int] | None:
        if self.page_start is None or self.page_end is None:
            return None
        return self.page_start, self.page_end


def section_under(section: str, prefix: str) -> bool:
    """True when ``section`` is ``prefix`` or a subsection of it ("4 Method > 4.2 DeepLIFT")."""
    if not section or not prefix:
        return False
    return section == prefix or section.startswith(prefix + " >")


def span_matches(chunk: RetrievedChunk, gold: GoldSpan) -> bool:
    if chunk.source != gold.document:
        return False
    pages = gold.pages()
    chunk_pages = chunk.pages()
    if (
        pages is not None
        and chunk_pages is not None
        and (chunk_pages[0] <= pages[1] and pages[0] <= chunk_pages[1])
    ):
        return True
    return gold.section_prefix is not None and section_under(chunk.section, gold.section_prefix)


def relevance_by_rank(chunks: Sequence[RetrievedChunk], gold: Sequence[GoldSpan]) -> list[bool]:
    """Per chunk in rank order: True when it covers a gold span that no earlier chunk covered."""
    covered: set[int] = set()
    relevant = []
    for chunk in chunks:
        new = {
            index
            for index, span in enumerate(gold)
            if index not in covered and span_matches(chunk, span)
        }
        covered |= new
        relevant.append(bool(new))
    return relevant


def recall_at_k(chunks: Sequence[RetrievedChunk], gold: Sequence[GoldSpan], k: int) -> float | None:
    """Share of gold spans covered by the top ``k`` chunks. None for unanswerable questions."""
    if not gold:
        return None
    covered = set()
    for chunk in chunks[:k]:
        covered |= {index for index, span in enumerate(gold) if span_matches(chunk, span)}
    return len(covered) / len(gold)


def hit_at_k(chunks: Sequence[RetrievedChunk], gold: Sequence[GoldSpan], k: int) -> float | None:
    """1.0 when at least one of the top ``k`` chunks matches any gold span, else 0.0.

    Unlike recall, a question with several gold spans scores 1.0 on one covered span. None for
    unanswerable questions.
    """
    if not gold:
        return None
    for chunk in chunks[:k]:
        if any(span_matches(chunk, span) for span in gold):
            return 1.0
    return 0.0


def mean_reciprocal_rank(
    chunks: Sequence[RetrievedChunk], gold: Sequence[GoldSpan]
) -> float | None:
    """1 / rank of the first chunk that matches any gold span; 0 when none does."""
    if not gold:
        return None
    for rank, chunk in enumerate(chunks, start=1):
        if any(span_matches(chunk, span) for span in gold):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(chunks: Sequence[RetrievedChunk], gold: Sequence[GoldSpan], k: int) -> float | None:
    """Discounted gain of the novelty-relevant top-``k`` chunks over the ideal ordering."""
    if not gold:
        return None
    relevant = relevance_by_rank(chunks[:k], gold)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, hit in enumerate(relevant, start=1) if hit)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
    return dcg / ideal


def scope_leak_fraction(
    chunks: Sequence[RetrievedChunk], allowed_scopes: Sequence[str]
) -> float | None:
    """Share of retrieved chunks whose scope is outside the allowed labels. None when empty."""
    if not chunks:
        return None
    allowed = set(allowed_scopes)
    leaked = sum(1 for chunk in chunks if chunk.scope not in allowed)
    return leaked / len(chunks)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, ``q`` in [0, 1]. Raises on an empty sequence."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return float(ordered[low])
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight
