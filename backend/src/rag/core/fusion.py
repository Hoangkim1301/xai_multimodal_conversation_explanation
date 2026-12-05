"""Reciprocal rank fusion (RRF) of several ranked lists of chunks. Pure Python.

score(chunk) = sum over the lists that contain it of 1 / (k + rank), with rank starting at 1
(the form in Cormack, Clarke and Buettcher 2009). Ties keep the order in which the chunk
first appeared, so the result is deterministic.
"""

from collections.abc import Sequence

from src.rag.core.types import Chunk


def rrf_fuse(rankings: Sequence[Sequence[Chunk]], *, k: int, top_k: int) -> list[Chunk]:
    """The best ``top_k`` chunks by reciprocal rank fusion of ``rankings``.

    Each list is best first. A chunk repeated inside one list counts once, at its first place.
    """
    if k < 0:
        raise ValueError("RRF k must be zero or positive.")

    scores: dict[str, float] = {}
    first_seen: dict[str, Chunk] = {}
    for ranking in rankings:
        seen_here: set[str] = set()
        rank = 0
        for chunk in ranking:
            if chunk.chunk_id in seen_here:
                continue
            seen_here.add(chunk.chunk_id)
            rank += 1
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)

    # dict order is first-seen order and sorted() is stable, so ties keep that order.
    order = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
    return [first_seen[chunk_id] for chunk_id in order[:top_k]]
