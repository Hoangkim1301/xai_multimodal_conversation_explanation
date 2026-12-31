"""Run one subagent: a ``create_agent`` loop over tools picked by name from the registry.

The subagent is a plain ``create_agent`` graph (LangChain's subagents-as-tools pattern, docs/adr/
0015). It gets the agent type's prompt, its own model-call cap and ``XAIToolGuard`` (so XAI tools
are still routed and validated), and a fresh conversation holding only the instructions.
"""

import asyncio
import contextvars
import dataclasses
import fnmatch
import logging
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass, field
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from src.agent.context import XAIContext, llm_model
from src.agent.llm_factory import create_llm
from src.agent.message_utils import message_content_to_text
from src.agent.middleware import XAIToolGuard
from src.agent.state import AgentState
from src.config.settings import settings
from src.subagents.agent_types import AgentType

logger = logging.getLogger(__name__)

MAX_REPORT_CHARS = 8000
LIMIT_REPLY = "Stopped: the subagent reached its model-call limit before finishing."
NO_TOOLS = frozenset({"task", "task_status", "render_spec"})
NO_TOOL_PATTERNS = ("render_*", "*_widget", "*_widget_*")
"""Never given to a subagent: itself (no recursion) and tools that render UI for the user."""

_agents: dict[tuple, Any] = {}


@dataclass
class SubagentResult:
    """What one subagent run produced."""

    agent: str
    instructions: str
    report: str = ""
    tool_calls: list[str] = field(default_factory=list)
    model_calls: int = 0
    error: str = ""

    def artifact(self) -> dict:
        return dataclasses.asdict(self)


def resolve_tools(
    patterns: Iterable[str], available: Iterable[BaseTool], hidden: Iterable[str] = ()
) -> list[BaseTool]:
    """The registry tools whose name matches a name or glob in ``patterns``, in registry order.
    ``task`` and UI-rendering tools never match; ``hidden`` names (inactive plugins) are dropped."""
    skip = NO_TOOLS | set(hidden)
    return [
        tool
        for tool in available
        if tool.name not in skip
        and not any(fnmatch.fnmatchcase(tool.name, pat) for pat in NO_TOOL_PATTERNS)
        and any(fnmatch.fnmatchcase(tool.name, pat) for pat in patterns)
    ]


class SubagentTurn(AgentMiddleware):
    """Sets the agent type's prompt and a fresh model per call, and caps the model calls."""

    def __init__(self, agent_type: AgentType) -> None:
        super().__init__()
        self._type = agent_type

    @hook_config(can_jump_to=["end"])
    def before_model(self, state, runtime):
        calls = sum(isinstance(m, AIMessage) for m in state.get("messages", []))
        if calls >= self._type.max_model_calls:
            return {"messages": [AIMessage(content=LIMIT_REPLY)], "jump_to": "end"}
        return None

    def _request(self, request):
        model = create_llm(
            model=self._type.model or llm_model(request.runtime.context), tags=["nostream"]
        )
        return request.override(
            model=model, system_message=SystemMessage(content=self._type.prompt)
        )

    def wrap_model_call(self, request, handler):
        return handler(self._request(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._request(request))


def build_agent(agent_type: AgentType, tools: list[BaseTool]):
    """The compiled subagent, cached per type and tool set."""
    from src.agent.nodes import _UnconfiguredModel

    key = (agent_type, tuple(tool.name for tool in tools))
    if key not in _agents:
        _agents[key] = create_agent(
            model=_UnconfiguredModel(),
            tools=tools,
            middleware=[SubagentTurn(agent_type), XAIToolGuard()],
            state_schema=AgentState,
            context_schema=XAIContext,
            name=f"subagent_{agent_type.name}",
        )
    return _agents[key]


def _isolated(coro: Awaitable) -> asyncio.Task:
    """Start ``coro`` in an empty context. Run inside the parent's context, a nested graph
    streams its messages and updates into the parent's stream (checked: the ``nostream`` tag does
    not stop it), so the subagent must not inherit the parent's run config."""
    return contextvars.Context().run(asyncio.get_running_loop().create_task, coro)


def _summarize(result: SubagentResult, messages: list[BaseMessage]) -> SubagentResult:
    ais = [m for m in messages if isinstance(m, AIMessage)]
    result.model_calls = len(ais)
    result.tool_calls = [call["name"] for m in ais for call in m.tool_calls or []]
    text = message_content_to_text(ais[-1].content).strip() if ais else ""
    result.report = text[:MAX_REPORT_CHARS]
    if len(text) > MAX_REPORT_CHARS:
        result.report += "\n[report cut]"
    if not result.report:
        result.error = "the subagent returned no text"
    return result


async def run_subagent(
    agent_type: AgentType,
    instructions: str,
    *,
    tools: list[BaseTool],
    state: dict | None = None,
    context: Any = None,
    timeout_s: float | None = None,
) -> SubagentResult:
    """Run the agent type on ``instructions`` and return its result. Never raises.

    ``state`` (the parent's ``model_catalog`` and ``active_image_id``) and ``context`` pass
    through so the guard routes models and image tools as it does for the main agent.
    """
    result = SubagentResult(agent=agent_type.name, instructions=instructions)
    state = state or {}
    payload = {
        "messages": [HumanMessage(content=instructions)],
        "model_catalog": state.get("model_catalog"),
        "active_image_id": state.get("active_image_id"),
    }
    config = {"recursion_limit": 2 * agent_type.max_model_calls + 10}
    limit = settings.subagents_timeout_s if timeout_s is None else timeout_s
    try:
        agent = build_agent(agent_type, tools)
        task = _isolated(agent.ainvoke(payload, config=config, context=context))
        output = await asyncio.wait_for(task, timeout=limit)
        return _summarize(result, list(output["messages"]))
    except (TimeoutError, asyncio.TimeoutError):
        result.error = f"the subagent timed out after {limit:g} s"
    except Exception as exc:
        logger.exception("subagent %s failed", agent_type.name)
        result.error = f"{type(exc).__name__}: {str(exc)[:300]}"
    return result


async def tools_for(agent_type: AgentType) -> list[BaseTool]:
    """The agent type's tools, picked by name from the final registry list at run time (so tools
    of other plugins appear when they are on). Plugin tools that are inactive now are left out."""
    from src.agent.plugins import turn_plugins
    from src.agent.tools.registry import LOADED_PLUGINS, TOOLS

    hidden = await asyncio.to_thread(lambda: turn_plugins(LOADED_PLUGINS).hidden_tools)
    main_only = {t.name for plugin in LOADED_PLUGINS if plugin.main_only for t in plugin.tools}
    return resolve_tools(agent_type.tools, TOOLS, hidden | main_only)
