"""Opt-in Langfuse tracing for the outer LangGraph graph.

Tracing is off unless ``LANGFUSE_PUBLIC_KEY``, ``LANGFUSE_SECRET_KEY`` and a host
(``LANGFUSE_HOST`` or ``LANGFUSE_BASE_URL``) are all set to non-empty values. A missing
``langfuse`` package (or ``langchain-core`` older than 1, which the LangChain integration of
SDK v5 needs), or a handler that fails to build, logs a warning and leaves the graph
untouched: importing the graph must never fail because of observability.
"""

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_HOST_VARIABLES = ("LANGFUSE_HOST", "LANGFUSE_BASE_URL")


def _is_set(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def tracing_requested() -> bool:
    """Whether every value needed to reach Langfuse is configured."""
    return (
        _is_set("LANGFUSE_PUBLIC_KEY")
        and _is_set("LANGFUSE_SECRET_KEY")
        and any(_is_set(name) for name in _HOST_VARIABLES)
    )


def make_callbacks() -> list[Any]:
    """Return the Langfuse callback handlers, or an empty list when tracing is off or broken."""
    if not tracing_requested():
        return []
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        logger.warning(
            "Langfuse keys are set but langfuse.langchain could not be imported; tracing is "
            "off. Install it with: pip install 'langfuse>=5,<6' (needs Python 3.11 or newer, "
            "langchain-core>=1 and openai>=1.0; ModuleNotFoundError can also mean langchain-core "
            "is older than 1)."
        )
        return []
    except Exception:
        logger.warning(
            "Langfuse keys are set but langfuse.langchain raised an unexpected error on import; "
            "tracing is off.",
            exc_info=True,
        )
        return []
    try:
        return [CallbackHandler()]
    except Exception:
        logger.warning(
            "Could not create the Langfuse callback handler; tracing is off.", exc_info=True
        )
        return []


def with_tracing(compiled: Any) -> Any:
    """Attach Langfuse callbacks to a compiled graph, or return it unchanged when tracing is off."""
    callbacks = make_callbacks()
    if not callbacks:
        return compiled
    logger.info("Langfuse tracing attached to the compiled graph")
    return compiled.with_config({"callbacks": callbacks})
