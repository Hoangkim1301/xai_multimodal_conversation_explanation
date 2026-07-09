from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.agent.nodes import (
    call_model,
    clarify_missing_args,
    route_model_selection,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.agent.tools.runner import run_tools

# --- Graph definition ---


def route_after_agent(state: AgentState) -> str:
    """Route to validate (when tool_calls) or END (when done)."""
    target = tools_condition(state)
    if target == END:
        return END
    return "route_model"


def route_after_model_routing(state: AgentState) -> str:
    """Route to validate when a model is selected, clarify otherwise."""
    if state.get("routing_ok", True):
        return "validate"
    return "clarify"


def route_after_validate(state: AgentState) -> str:
    """Route to tools if args are valid, clarify otherwise."""
    if state.get("validation_ok", True):
        return "tools"
    return "clarify"


builder = StateGraph(AgentState)

builder.add_node("agent", call_model)
builder.add_node("route_model", route_model_selection)
builder.add_node("validate", validate_tool_args)
builder.add_node("clarify", clarify_missing_args)
builder.add_node("tools", run_tools)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_conditional_edges("route_model", route_after_model_routing)
builder.add_conditional_edges("validate", route_after_validate)
builder.add_edge("clarify", END)
builder.add_edge("tools", "agent")

# LangGraph Server manages the checkpointer automatically.
# Do NOT pass checkpointer= here when using `langgraph dev`.
graph = builder.compile()
