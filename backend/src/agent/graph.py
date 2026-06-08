from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.nodes import (
    call_model,
    clarify_missing_args,
    generate_conversation_title,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS

# --- Graph definition ---


def route_after_agent(state: AgentState) -> str:
    """Route to validate (when tool_calls) or generate_title (when done)."""
    target = tools_condition(state)
    if target == END:
        return "generate_title"
    return "validate"


def route_after_validate(state: AgentState) -> str:
    """Route to tools if args are valid, clarify otherwise."""
    if state.get("validation_ok", True):
        return "tools"
    return "clarify"


builder = StateGraph(AgentState)

builder.add_node("agent", call_model)
builder.add_node("validate", validate_tool_args)
builder.add_node("clarify", clarify_missing_args)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("generate_title", generate_conversation_title)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_conditional_edges("validate", route_after_validate)
builder.add_edge("clarify", END)
builder.add_edge("tools", "agent")
builder.add_edge("generate_title", END)

# LangGraph Server manages the checkpointer automatically.
# Do NOT pass checkpointer= here when using `langgraph dev`.
graph = builder.compile()
