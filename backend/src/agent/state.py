from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Conversation state for the XAI agent.

    Inherits the `messages` key from MessagesState with a built-in
    list-append reducer — correct for multi-turn dialogue history.
    """

    validation_ok: bool | None = None
    """Set by validate node: True if all tool call args are valid,
    False if any clarification is needed."""

    missing_args_info: list[dict] | None = None
    """List of {tool_name, missing_args, suggestion} for the clarify node."""
    # not using Annotated reducers because these are overwritten per-turn

    routing_ok: bool | None = None
    """Set by the routing node: True when a suitable model is selected automatically."""

    selected_model_id: str | None = None
    """The model selected by metadata-first routing for the current turn."""

    routing_reason: str | None = None
    """Short explanation describing why the selected model was chosen."""

    routing_confidence: str | None = None
    """Confidence label from the routing helper: none | low | ambiguous | high."""

    routing_candidates: list[dict] | None = None
    """Top candidate models shown to the user when clarification is needed."""

    model_catalog: list[dict] | None = None
    """Compact catalog of registered models injected into the LLM context each turn."""
