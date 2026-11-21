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
