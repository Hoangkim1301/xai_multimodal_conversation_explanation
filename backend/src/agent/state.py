from langgraph.graph import MessagesState
from typing import Annotated, Optional


class AgentState(MessagesState):
    """Conversation state for the XAI agent.

    Inherits the `messages` key from MessagesState with a built-in
    list-append reducer — correct for multi-turn dialogue history.
    """

    validation_ok: Optional[bool] = None
    """Set by validate node: True if all tool call args are valid,
    False if any clarification is needed."""

    missing_args_info: Optional[list[dict]] = None
    """List of {tool_name, missing_args, suggestion} for the clarify node."""
    # not using Annotated reducers because these are overwritten per-turn

    routing_ok: Optional[bool] = None
    """Set by the routing node: True when a suitable model is selected automatically."""

    selected_model_id: Optional[str] = None
    """The model selected by metadata-first routing for the current turn."""

    routing_reason: Optional[str] = None
    """Short explanation describing why the selected model was chosen."""

    routing_confidence: Optional[str] = None
    """Confidence label from the routing helper: none | low | ambiguous | high."""

    routing_candidates: Optional[list[dict]] = None
    """Top candidate models shown to the user when clarification is needed."""

    model_catalog: Optional[list[dict]] = None
    """Compact catalog of registered models injected into the LLM context each turn."""
