"""Graph nodes: per-turn preparation and the agent that runs the tool loop.

The outer graph runs `prepare` (model catalog and thread image into the state)
and then the agent. The agent is a `create_agent` graph built once. Per request,
TurnContext sets the model, system prompt and image; XAIToolGuard checks each tool
call. The agent is used as a node, so the frontend must stream with subgraphs on
to receive its token-level messages. The client's `context` run parameter
(`XAIContext`) reaches the agent's middleware as `runtime.context`.
"""

from langchain.agents import create_agent
from langgraph.runtime import Runtime

from src.agent.context import XAIContext
from src.agent.llm_factory import create_llm
from src.agent.middleware import ToolSelectedEvents, TurnContext, XAIToolGuard, stream_writer
from src.agent.model_routing import build_runtime_model_catalog
from src.agent.state import AgentState
from src.agent.thread_context import get_active_image_instance_id
from src.agent.tools.registry import LOADED_PLUGINS, TOOLS


def prepare_turn(state: AgentState, runtime: Runtime[XAIContext]) -> dict:
    """Prepare the per-turn context: model catalog and the thread's image attachment."""
    stream_writer()(
        {"ns": "step", "data": {"step": "analyzing", "label": "Analyzing your query..."}}
    )
    return {
        "model_catalog": build_runtime_model_catalog(),
        "active_image_id": get_active_image_instance_id(runtime.context),
    }


def build_agent():
    """Build the agent graph once. The model here is replaced on every request."""
    return create_agent(
        model=create_llm(),
        tools=TOOLS,
        middleware=[TurnContext(plugins=LOADED_PLUGINS), XAIToolGuard(), ToolSelectedEvents()],
        state_schema=AgentState,
        context_schema=XAIContext,
        name="simxai_agent",
    )
