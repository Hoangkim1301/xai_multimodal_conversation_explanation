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

    available_model_ids: list[str] | None = None
    """Models the agent may see and use this run. `None` means every registered model, an empty
    list means none, otherwise only the listed IDs. Evaluation runs send just the scenario's
    models; the UI sends the user's selection."""


def available_model_ids(context: "XAIContext | None") -> list[str] | None:
    """The run's model scope, or `None` (all models) when the client sent none."""
    return None if context is None else context.available_model_ids
