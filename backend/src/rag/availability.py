"""Whether any document is indexed, read at most once per TTL and never per query.

The agent asks this once per model call (``Plugin.active``). Without the cache that would be a
store query on every model call. The answer is cached for ``TTL_S`` seconds. ``invalidate``
drops it after an ingest or a delete in this process. The LangGraph server (which runs the
agent) and the FastAPI process (which runs ingest and delete) are separate processes, so the
agent sees a change made by FastAPI only when the TTL expires.

A store that cannot be reached counts as "no documents": the agent then runs with the prompt
and tool list of RAG off, and the failure is logged, not raised.
"""

from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)

TTL_S = 30.0
"""Seconds a document count stays cached before the next model call re-reads it."""

_lock = threading.Lock()
_cached: tuple[float, bool] | None = None


def documents_indexed() -> bool:
    """True when at least one document is stored. Cached for ``TTL_S`` seconds."""
    global _cached
    now = time.monotonic()
    with _lock:
        if _cached is not None and now - _cached[0] < TTL_S:
            return _cached[1]
    indexed = _count_documents() > 0
    with _lock:
        _cached = (time.monotonic(), indexed)
    return indexed


def invalidate() -> None:
    """Forget the cached answer, so the next model call re-reads the store."""
    global _cached
    with _lock:
        _cached = None


def _count_documents() -> int:
    from src.rag import service  # lazy: the gate module itself stays free of the store
    from src.rag.core.types import GLOBAL_LABEL

    try:
        # Only the documents the agent can search (global); eval scopes are not searched.
        return sum(1 for doc in service.list_documents() if doc.scope == GLOBAL_LABEL)
    except Exception:  # fail-soft: no store means no document tools or prompt text this call
        logger.warning(
            "Could not count indexed documents; document search is left out.", exc_info=True
        )
        return 0
