from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.nodes import call_model, generate_conversation_title
from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS

# --- Graph definition ---


def route_after_agent(state: AgentState) -> str:
    """Route to `generate_title` on first exchange, otherwise follow tools_condition."""
    target = tools_condition(state)
    if target == END:
        return "generate_title"
    return target


builder = StateGraph(AgentState)

builder.add_node("agent", call_model)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("generate_title", generate_conversation_title)

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route_after_agent)
builder.add_edge("tools", "agent")
builder.add_edge("generate_title", END)

# LangGraph Server manages the checkpointer automatically.
# Do NOT pass checkpointer= here when using `langgraph dev`.
graph = builder.compile()
