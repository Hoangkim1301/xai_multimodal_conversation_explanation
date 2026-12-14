"""Langfuse span for one document search. A no-op unless Langfuse is configured.

The span is a retriever observation under the current trace: the agent's tool call runs the
search on a worker thread with a copied context (``plugin.py``), so the span lands in the turn's
trace. It records the RagConfig, the query, the mode that ran and the ids of the chunks shown to
the model. Observability never breaks a search: a failure to open the span only logs, and an
exception raised by the search itself still propagates.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from src.agent.tracing import tracing_requested
from src.rag.core.types import RagConfig

logger = logging.getLogger(__name__)

SPAN_NAME = "rag.search"


class _NoopSpan:
    def update(self, **_: Any) -> None:
        """Nothing to record when tracing is off."""


_NOOP = _NoopSpan()


@contextmanager
def retrieval_span(query: str, config: RagConfig, max_tokens: int) -> Iterator[Any]:
    """Yield a span to ``update(output=...)``; a no-op object when Langfuse is off or broken."""
    opened = _open_span(query, config, max_tokens)
    if opened is None:
        yield _NOOP
        return
    with opened as span:
        yield span


def _open_span(query: str, config: RagConfig, max_tokens: int):
    if not tracing_requested():
        return None
    try:
        from langfuse import get_client

        return get_client().start_as_current_observation(
            name=SPAN_NAME,
            as_type="retriever",
            input={"query": query},
            metadata={"rag_config": dataclasses.asdict(config), "max_tokens": max_tokens},
        )
    except Exception:
        logger.warning(
            "Could not open the Langfuse retrieval span; tracing is skipped.", exc_info=True
        )
        return None
