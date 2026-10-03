from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.agent.nodes import call_model, clarify_missing_args, validate_tool_args
from src.agent.state import AgentState
from src.agent.tools.runner import run_tools


def route_from_agent(state: AgentState) -> str:
    """Route to validation when the main model requested a tool."""
    return "validate" if tools_condition(state) != END else END


def route_from_validate(state: AgentState) -> str:
    """Route to tools only when model and tool arguments are valid."""
    if state.get("routing_ok", True) and state.get("validation_ok", True):
        return "tools"
    return "clarify"


builder = StateGraph(AgentState)
builder.add_node("agent", call_model)
builder.add_node("validate", validate_tool_args)
builder.add_node("clarify", clarify_missing_args)
builder.add_node("tools", run_tools)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_from_agent)
builder.add_conditional_edges("validate", route_from_validate)
builder.add_edge("clarify", END)
builder.add_edge("tools", "agent")
graph = builder.compile()
