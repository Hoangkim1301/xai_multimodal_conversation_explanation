"""Subagents plugin entry (``PLUGIN``): the ``task`` and ``task_status`` tools. The agent registry
imports this module only when ``SUBAGENTS_ENABLED`` is true (docs/adr/0015)."""

import json

from langchain.tools import ToolRuntime
from langchain_core.tools import tool

from src.agent.plugins import Plugin, PluginUnavailable
from src.subagents import background as runs
from src.subagents.agent_types import scan_agent_types
from src.subagents.runner import run_subagent, tools_for

AGENT_TYPES = scan_agent_types()

_TASK_DESCRIPTION = (
    "Delegate a self-contained job to a subagent that works in its own context and returns one "
    "report. Worth it for long multi-step work, research across several sources, or keeping this "
    "conversation small. Not worth it for a single tool call or a direct answer: do those "
    "yourself. The subagent sees only `instructions`, so put the whole job, the facts it needs "
    "and the form of result you want into it. With background=true the job runs on after this "
    "turn and the call returns a task id at once; read it later with task_status.\n"
    "Available agents:\n{index}"
)


def _thread_id(runtime: ToolRuntime) -> str | None:
    return getattr(runtime.context, "thread_id", None)


def _state(runtime: ToolRuntime) -> dict:
    state = runtime.state or {}
    return {key: state.get(key) for key in ("model_catalog", "active_image_id")}


@tool(
    "task",
    description=_TASK_DESCRIPTION.format(
        index="\n".join(f"- {t.name}: {t.description}" for t in AGENT_TYPES.values())
    ),
    response_format="content_and_artifact",
)
async def task(
    agent: str, instructions: str, runtime: ToolRuntime, background: bool = False
) -> tuple[str, dict]:
    agent_type = AGENT_TYPES.get((agent or "").strip())
    if agent_type is None:
        return f"ERROR: unknown agent {agent!r}. Available agents: {', '.join(AGENT_TYPES)}.", {
            "agent": agent,
            "instructions": instructions,
            "error": "unknown agent",
        }
    if not (instructions or "").strip():
        return "ERROR: instructions are empty.", {"agent": agent, "error": "empty instructions"}
    if background:
        try:
            task_id = await runs.start(
                agent_type.name, instructions, runtime.context, _thread_id(runtime)
            )
        except Exception as exc:
            return f"ERROR: could not start the background task: {exc}", {"agent": agent}
        return (
            f"Started background task {task_id}. Read it later with task_status.",
            {"agent": agent_type.name, "instructions": instructions, "task_id": task_id},
        )
    result = await run_subagent(
        agent_type,
        instructions,
        tools=await tools_for(agent_type),
        state=_state(runtime),
        context=runtime.context,
    )
    if result.error:
        return f"ERROR: subagent {agent_type.name} failed: {result.error}", result.artifact()
    return result.report, result.artifact()


@tool("task_status", response_format="content_and_artifact")
async def task_status(task_id: str) -> tuple[str, dict]:
    """Check a background task started with `task(..., background=true)`. Returns running, or
    the finished report, or the error.

    Args:
        task_id: The id `task` returned.
    """
    try:
        info = await runs.status((task_id or "").strip())
    except Exception as exc:
        return f"ERROR: cannot read task {task_id!r}: {exc}", {"task_id": task_id}
    if info["status"] == "running":
        return f"Task {task_id} is still running.", info
    if info["status"] == "failed":
        return f"ERROR: task {task_id} failed: {info.get('error')}", info
    return str(info.get("report") or json.dumps(info)), info


def _startup_check() -> None:
    if not AGENT_TYPES:
        raise PluginUnavailable("no valid AGENT.md found")


PLUGIN = Plugin(name="subagents", tools=[task, task_status], startup_check=_startup_check)
