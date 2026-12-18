"""The ``subagent`` graph (registered in ``langgraph.json``): runs one agent type to the end as a
LangGraph run, so a background task keeps going after the parent turn. Input: ``agent`` and
``instructions``; output: ``report``, ``tool_calls``, ``model_calls``, ``error``."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from src.agent.context import XAIContext, available_model_ids
from src.agent.model_routing import build_runtime_model_catalog
from src.agent.thread_context import get_active_image_instance_id


class SubagentState(TypedDict, total=False):
    agent: str
    instructions: str
    report: str
    tool_calls: list[str]
    model_calls: int
    error: str


async def run(state: SubagentState, runtime: Runtime[XAIContext]) -> dict:
    import asyncio

    from src.subagents.plugin import AGENT_TYPES
    from src.subagents.runner import run_subagent, tools_for

    agent_type = AGENT_TYPES.get(state.get("agent", ""))
    if agent_type is None:
        return {"error": f"unknown agent type {state.get('agent')!r}"}
    catalog, image_id = await asyncio.to_thread(
        lambda: (
            build_runtime_model_catalog(available_model_ids(runtime.context)),
            get_active_image_instance_id(runtime.context),
        )
    )
    result = await run_subagent(
        agent_type,
        state.get("instructions", ""),
        tools=await tools_for(agent_type),
        state={"model_catalog": catalog, "active_image_id": image_id},
        context=runtime.context,
    )
    return {
        "report": result.report,
        "tool_calls": result.tool_calls,
        "model_calls": result.model_calls,
        "error": result.error,
    }


_builder = StateGraph(SubagentState, context_schema=XAIContext)
_builder.add_node("run", run)
_builder.add_edge(START, "run")
_builder.add_edge("run", END)
graph = _builder.compile()
