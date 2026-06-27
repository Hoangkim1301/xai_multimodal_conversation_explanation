"""Tool execution wrapper with step event emission."""

from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode
from langgraph.types import StreamWriter

from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS

_tool_node = ToolNode(TOOLS)


def run_tools(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Execute tool calls and emit a step event to the frontend.

    Wraps LangGraph's ToolNode to emit a ``running_tool`` custom event
    before delegating to the actual tool executor. The frontend uses
    this event to display "Running: tool_name" in the step indicator.
    """
    tool_names: list[str] = []
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            tool_names = [tc["name"] for tc in last.tool_calls]

    name = tool_names[0] if tool_names else "tool"
    writer({
        "ns": "step",
        "data": {
            "step": "running_tool",
            "label": f"Running: {name}",
            "tool": name,
        },
    })

    return _tool_node.invoke(state, config)


__all__ = ["run_tools"]
