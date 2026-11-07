"""Typed per-run context for the XAI agent.

The client sends it as the LangGraph `context` run parameter. LangGraph exposes
it as `runtime.context` in graph nodes and in agent middleware, and it is not
stored in the graph state.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class XAIContext:
    """Immutable data the client supplies with each run."""

    thread_id: str | None = None
    """LangGraph thread id; selects the chat's image attachment."""
