"""Graph nodes: per-turn preparation and the agent that runs the tool loop.

The outer graph runs `prepare` (model catalog and thread image into the state)
and then the agent. The agent is a `create_agent` graph built once. Per request,
TurnContext sets the model, system prompt and image; XAIToolGuard checks each tool
call. The agent is used as a node, so the frontend must stream with subgraphs on
to receive its token-level messages. The client's `context` run parameter
(`XAIContext`) reaches the agent's middleware as `runtime.context`.
"""

from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langgraph.runtime import Runtime

from src.agent.approvals import approval_middleware
from src.agent.context import XAIContext, available_model_ids
from src.agent.middleware import ToolSelectedEvents, TurnContext, XAIToolGuard, stream_writer
from src.agent.model_routing import build_runtime_model_catalog
from src.agent.plugins import unguarded_tool_names
from src.agent.state import AgentState
from src.agent.thread_context import get_active_image_instance_id
from src.agent.tools.registry import LOADED_PLUGINS, TOOLS
from src.config.runtime_config import guard_layers


def prepare_turn(state: AgentState, runtime: Runtime[XAIContext]) -> dict:
    """Prepare the per-turn context: model catalog and the thread's image attachment."""
    stream_writer()(
        {"ns": "step", "data": {"step": "analyzing", "label": "Analyzing your query..."}}
    )
    return {
        "model_catalog": build_runtime_model_catalog(available_model_ids(runtime.context)),
        "active_image_id": get_active_image_instance_id(runtime.context),
    }


class _UnconfiguredModel(BaseChatModel):
    """Import-time stand-in for the agent model. It never reads LLM config or calls an endpoint.

    TurnContext.wrap_model_call replaces it with the real client on every model call, so it
    must never run. Reaching it means a model call bypassed the middleware.
    """

    @property
    def _llm_type(self) -> str:
        return "unconfigured"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        raise RuntimeError(
            "The agent model is replaced per request; this placeholder must not run."
        )


def _guard_middleware() -> tuple[list, list]:
    """Middleware of the layers named in GUARD_LAYERS, as (outer, inner). With none set,
    src.guards is not imported. Outer guards wrap TurnContext (gates, tool policy). Inner guards
    run after it, for example the prompt rules that are appended to the prompt it sets."""
    layers = guard_layers()
    if not layers:
        return [], []
    from src.guards import build_guards

    guards = build_guards(layers)
    inner = [g for g in guards if getattr(g, "inner", False)]
    return [g for g in guards if g not in inner], inner


def build_agent():
    """Build the agent graph once. The model is a placeholder; TurnContext sets the real one."""
    outer, inner = _guard_middleware()
    return create_agent(
        model=_UnconfiguredModel(),
        tools=TOOLS,
        middleware=[
            *outer,
            TurnContext(plugins=LOADED_PLUGINS),
            *inner,
            *approval_middleware(LOADED_PLUGINS),
            XAIToolGuard(unguarded_tool_names(LOADED_PLUGINS)),
            ToolSelectedEvents(),
        ],
        state_schema=AgentState,
        context_schema=XAIContext,
        name="simxai_agent",
    )
