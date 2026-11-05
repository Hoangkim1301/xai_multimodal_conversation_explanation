from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Conversation state for the XAI agent.

    Inherits the `messages` key from MessagesState with a built-in
    list-append reducer — correct for multi-turn dialogue history.
    """

    # not using Annotated reducers because these are overwritten per-turn
    model_catalog: list[dict] | None = None
    """Compact catalog of registered models, written by the prepare node each turn."""

    active_image_id: str | None = None
    """Image attachment for this chat thread, written by the prepare node each turn."""

    routing_ok: bool | None = None
    """Model routing flag from the routing helper (legacy; not set by the current graph)."""

    selected_model_id: str | None = None
    """Model selected by the routing helper (legacy; not set by the current graph)."""

    routing_reason: str | None = None
    """Short explanation of the routing decision (legacy; not set by the current graph)."""

    routing_confidence: str | None = None
    """Confidence label from the routing helper (legacy; not set by the current graph)."""

    routing_candidates: list[dict] | None = None
    """Candidate models from the routing helper (legacy; not set by the current graph)."""
