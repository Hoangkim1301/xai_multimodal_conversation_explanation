from langgraph.graph import END, START, StateGraph

from src.agent.nodes import prepare_turn, run_agent
from src.agent.state import AgentState

builder = StateGraph(AgentState)
builder.add_node("prepare", prepare_turn)
builder.add_node("agent", run_agent)
builder.add_edge(START, "prepare")
builder.add_edge("prepare", "agent")
builder.add_edge("agent", END)
graph = builder.compile()
