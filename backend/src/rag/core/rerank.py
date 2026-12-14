"""Optional reranking of retrieved candidates. Pure Python: no HTTP client and no LLM here.

``retrieve_reranked`` fetches a larger candidate pool, asks a reranker to reorder it and keeps
``top_k``. A reranker that cannot be built, fails, or runs past the timeout is skipped: the caller
gets the candidates in their retrieved order plus the reason, and the reason is logged once. The
search never fails because of the reranker. The transports live in ``plugins/rerankers.py``.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from src.rag.core.types import Chunk, Reranker

logger = logging.getLogger(__name__)

POOL_FACTOR = 4
POOL_MIN = 20
"""Candidates fetched for reranking: ``max(top_k * POOL_FACTOR, POOL_MIN)``."""

LLM_MAX_CANDIDATES = 30
"""Passages the LLM reranker scores in one call. Later candidates keep their order, after them."""

LLM_PASSAGE_CHARS = 800
"""Characters of each passage shown to the LLM reranker."""

REASON_CHARS = 200
"""Longest skip reason shown in the tool result."""


class RerankerUnavailable(RuntimeError):
    """The reranker is not configured (for example no endpoint URL). Reranking is skipped."""


class RerankerError(RuntimeError):
    """The reranker answered, but not with a usable ordering. Reranking is skipped."""


@dataclass(frozen=True)
class RerankOutcome:
    chunks: list[Chunk]
    """Best ``top_k`` chunks: reranked when ``skipped`` is empty, retrieved order otherwise."""

    skipped: str = ""
    """Why reranking did not run; empty when it did."""


def rerank_pool(top_k: int) -> int:
    """How many candidates to fetch before reranking."""
    return max(top_k * POOL_FACTOR, POOL_MIN)


def rerank_mode(mode: str, name: str, outcome: RerankOutcome) -> str:
    """The retrieval mode label the tool result shows, with the reranker state appended."""
    if outcome.skipped:
        return f"{mode}, rerank skipped: {outcome.skipped}"
    return f"{mode}, reranked by {name}"


def retrieve_reranked(
    *,
    fetch: Callable[[int], list[Chunk]],
    build: Callable[[], Reranker],
    query: str,
    top_k: int,
    timeout_s: float,
) -> RerankOutcome:
    """Fetch candidates, rerank them under a timeout, return ``top_k``.

    ``fetch(n)`` returns up to ``n`` chunks in retrieved order. A store error from ``fetch``
    propagates; any error from ``build`` or the reranker becomes a skip.
    """
    try:
        reranker = build()
    except Exception as exc:  # misconfiguration is a skip, not a failed search
        return _skipped(fetch(top_k), _reason(exc))

    candidates = fetch(rerank_pool(top_k))
    if not candidates:
        return RerankOutcome(chunks=[])
    try:
        ordered = _checked(_run_with_timeout(reranker, query, candidates, timeout_s), candidates)
    except concurrent.futures.TimeoutError:
        return _skipped(candidates[:top_k], f"timed out after {timeout_s:g} s")
    except Exception as exc:  # the endpoint or the LLM failed or answered unusably
        return _skipped(candidates[:top_k], _reason(exc))
    return RerankOutcome(chunks=ordered[:top_k])


def order_by_scores(docs: Sequence[Chunk], scores: Sequence[float]) -> list[Chunk]:
    """Documents sorted by score, highest first; equal scores keep their input order."""
    if len(scores) != len(docs):
        raise RerankerError(f"got {len(scores)} scores for {len(docs)} documents")
    order = sorted(range(len(docs)), key=lambda index: (-scores[index], index))
    return [docs[index] for index in order]


def scores_from_rerank_results(payload: Any, count: int) -> list[float]:
    """Relevance per document, read from a Cohere-style ``{"results": [{index, relevance_score}]}``.

    The route must score every document exactly once; anything else raises ``RerankerError``.
    """
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise RerankerError("rerank response has no results list")
    scores: dict[int, float] = {}
    for item in results:
        index = item.get("index") if isinstance(item, dict) else None
        score = item.get("relevance_score") if isinstance(item, dict) else None
        if type(index) is not int or not 0 <= index < count or index in scores:
            raise RerankerError("rerank response has a missing, repeated or out-of-range index")
        if not _is_number(score):
            raise RerankerError("rerank response has no numeric relevance_score")
        scores[index] = float(score)
    if len(scores) != count:
        raise RerankerError(f"rerank response scored {len(scores)} of {count} documents")
    return [scores[index] for index in range(count)]


def scoring_prompt(query: str, docs: Sequence[Chunk]) -> str:
    """One prompt that asks for a JSON list of scores, one per passage, in passage order."""
    passages = "\n\n".join(
        f"[{index}] {doc.text[:LLM_PASSAGE_CHARS]}" for index, doc in enumerate(docs)
    )
    return (
        "Score how well each passage helps answer the question, from 0 (irrelevant) to 10 "
        "(answers it directly). Reply with JSON only, in the form "
        '{"scores": [s0, s1, ...]} with one number per passage, in passage order.\n\n'
        f"Question: {query}\n\nPassages:\n\n{passages}"
    )


_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_llm_scores(text: str, count: int) -> list[float]:
    """The ``scores`` list from an LLM reply. Tolerates text around the JSON object."""
    match = _JSON_OBJECT.search(text)
    if match is None:
        raise RerankerError("LLM reranker reply had no JSON object")
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise RerankerError("LLM reranker reply was not valid JSON") from exc
    scores = payload.get("scores") if isinstance(payload, dict) else None
    if not isinstance(scores, list) or len(scores) != count or not all(map(_is_number, scores)):
        raise RerankerError(f"LLM reranker did not score {count} passages")
    return [float(score) for score in scores]


_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag-rerank")
_logged_reasons: set[str] = set()
_logged_lock = threading.Lock()


def _run_with_timeout(
    reranker: Reranker, query: str, candidates: list[Chunk], timeout_s: float
) -> list[Chunk]:
    """Run the reranker on the shared pool. A timeout leaves the call running in the background,
    as the search tool does; its result is discarded."""
    return _pool.submit(reranker.rerank, query, candidates).result(timeout=timeout_s)


def _checked(ordered: list[Chunk], candidates: list[Chunk]) -> list[Chunk]:
    """A reranker may drop documents but must not invent or repeat them."""
    known = {chunk.chunk_id for chunk in candidates}
    returned = [chunk.chunk_id for chunk in ordered]
    if len(returned) != len(set(returned)) or not set(returned) <= known:
        raise RerankerError("reranker returned documents that were not candidates")
    return ordered


def _skipped(chunks: list[Chunk], reason: str) -> RerankOutcome:
    with _logged_lock:
        first_time = reason not in _logged_reasons
        _logged_reasons.add(reason)
    if first_time:
        logger.warning("RAG rerank skipped: %s", reason)
    return RerankOutcome(chunks=list(chunks), skipped=reason)


def _reason(exc: BaseException) -> str:
    """A configuration message as it is; any other failure with its exception type first."""
    if isinstance(exc, RerankerUnavailable | RerankerError):
        text = str(exc)
    else:
        text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    return text[:REASON_CHARS]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
