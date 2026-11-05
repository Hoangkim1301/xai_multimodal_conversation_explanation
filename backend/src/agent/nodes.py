"""Graph nodes: per-turn preparation and the create_agent tool loop.

The graph controls the turn: it prepares the per-turn context and runs one
agent node. Inside that node, create_agent loops (model, tools, model, ...)
until the model replies without tool calls. Code-level checks on each tool call
live in src/agent/middleware.py.
"""

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.errors import GraphRecursionError

from src.agent.llm_factory import create_llm
from src.agent.message_utils import add_llm_name_metadata, normalize_ai_message_content
from src.agent.middleware import StepWriter, ToolSelectedEvents, XAIToolGuard
from src.agent.model_routing import build_runtime_model_catalog
from src.agent.state import AgentState
from src.agent.thread_context import (
    get_active_image_instance_id,
    is_unsupported_multimodal_error,
    with_attachment_unavailable_notice,
    with_thread_image,
)
from src.agent.tools.registry import TOOLS
from src.config.prompts import build_system_prompt
from src.config.runtime_config import llm_config

MAX_AGENT_STEPS = 40
"""LangGraph steps allowed for one user turn (model, tool and middleware steps)."""

_STEP_LIMIT_REPLY = (
    "I could not finish that request within the tool-step limit. "
    "Please narrow the question or ask about one thing at a time."
)


def _step_writer() -> StepWriter:
    """Stream writer for step events; a no-op outside a graph run (e.g. unit tests)."""
    try:
        return get_stream_writer()
    except RuntimeError:
        return lambda event: None


def prepare_turn(state: AgentState, config: RunnableConfig) -> dict:
    """Prepare the per-turn context: model catalog and the thread's image attachment."""
    _step_writer()(
        {"ns": "step", "data": {"step": "analyzing", "label": "Analyzing your query..."}}
    )
    return {
        "model_catalog": build_runtime_model_catalog(),
        "active_image_id": get_active_image_instance_id(config),
    }


def run_agent(state: AgentState, config: RunnableConfig) -> dict:
    """Run the create_agent loop for this turn and return only the new messages."""
    history = list(state.get("messages", []))
    agent_config = {
        "configurable": config.get("configurable", {}),
        "callbacks": config.get("callbacks"),
        "recursion_limit": MAX_AGENT_STEPS,
    }
    try:
        new_messages = _run_loop(
            history,
            catalog=state.get("model_catalog") or build_runtime_model_catalog(),
            image_id=state.get("active_image_id"),
            agent_config=agent_config,
            config=config,
            writer=_step_writer(),
        )
    except GraphRecursionError:
        new_messages = [
            add_llm_name_metadata(AIMessage(content=_STEP_LIMIT_REPLY), llm_config().agent_model)
        ]
    return {"messages": new_messages}


def _build_agent(catalog: list[dict], image_id: str | None, writer: StepWriter):
    return create_agent(
        model=create_llm(),
        tools=TOOLS,
        system_prompt=build_system_prompt(catalog),
        middleware=[
            XAIToolGuard(active_image_id=image_id, writer=writer),
            ToolSelectedEvents(writer=writer),
        ],
        name="simxai_agent",
    )


def _run_loop(
    history: list[BaseMessage],
    *,
    catalog: list[dict],
    image_id: str | None,
    agent_config: dict,
    config: RunnableConfig,
    writer: StepWriter,
) -> list[BaseMessage]:
    agent = _build_agent(catalog, image_id, writer)
    prepared = with_thread_image(history, config)
    try:
        result = agent.invoke({"messages": prepared}, config=agent_config)
    except Exception as exc:
        if not is_unsupported_multimodal_error(exc):
            raise
        # The provider rejected image input: retry once with a text-only notice.
        fallback = with_attachment_unavailable_notice(history, config)
        result = agent.invoke({"messages": fallback}, config=agent_config)
        prepared = fallback

    model_name = llm_config().agent_model
    new_messages = []
    for message in result["messages"][len(prepared) :]:
        if isinstance(message, AIMessage):
            message = add_llm_name_metadata(normalize_ai_message_content(message), model_name)
        new_messages.append(message)
    return new_messages
