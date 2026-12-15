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

    llm_model: str | None = None
    """Chat model the user picked in the composer for this run. `None` uses the saved or
    configured `agent_model`."""

    prompt_label: str | None = None
    """Langfuse label of the system prompt version to use (for example `simple`). `None` uses the
    `production` label and falls back to the local prompt when Langfuse is unreachable. An
    explicit label never falls back: a missing label or server fails the model call, so a prompt
    comparison cannot silently score the wrong text. Evaluation runs set it."""


def prompt_label(context: "XAIContext | None") -> str | None:
    """The run's requested prompt label, or `None` for the default (`production`)."""
    label = None if context is None else context.prompt_label
    return label.strip() or None if isinstance(label, str) else None


def llm_model(context: "XAIContext | None") -> str | None:
    """The run's chosen chat model, or `None` for the configured default."""
    name = None if context is None else context.llm_model
    return name.strip() or None if isinstance(name, str) else None


def available_model_ids(context: "XAIContext | None") -> list[str] | None:
    """The run's model scope, or `None` (all models) when the client sent none."""
    return None if context is None else context.available_model_ids
