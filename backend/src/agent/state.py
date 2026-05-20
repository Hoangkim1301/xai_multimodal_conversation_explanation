from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """Conversation state for the XAI agent.

    Inherits the `messages` key from MessagesState with a built-in
    list-append reducer — correct for multi-turn dialogue history.
    Extended in later milestones with fields like `model_id` and
    `clarification_needed`.
    """

    pass
