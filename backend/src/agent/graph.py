from langgraph.graph import END, START, StateGraph

from src.agent.context import XAIContext
from src.agent.nodes import build_agent, prepare_turn
from src.agent.state import AgentState
from src.agent.tracing import with_tracing

builder = StateGraph(AgentState, context_schema=XAIContext)
builder.add_node("prepare", prepare_turn)
builder.add_node("agent", build_agent())
builder.add_edge(START, "prepare")
builder.add_edge("prepare", "agent")
builder.add_edge("agent", END)
graph = with_tracing(builder.compile())
