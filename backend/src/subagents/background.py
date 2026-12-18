"""Background subagent runs: a LangGraph run of the ``subagent`` graph (``graph.py``), started
through the LangGraph SDK so it outlives the parent turn and survives in the server's own store.
The task id is the id of the run's thread."""

from dataclasses import asdict, is_dataclass
from typing import Any

from langgraph_sdk import get_client

from src.config.settings import settings

GRAPH_ID = "subagent"


def _client():
    # No URL inside the LangGraph server: the SDK then calls the server in-process.
    return get_client(url=settings.langgraph_url or None)


async def start(agent: str, instructions: str, context: Any, parent_thread_id: str | None) -> str:
    """Start the run and return the task id without waiting for it."""
    client = _client()
    thread = await client.threads.create(
        metadata={"kind": "subagent", "agent": agent, "parent_thread_id": parent_thread_id}
    )
    await client.runs.create(
        thread["thread_id"],
        GRAPH_ID,
        input={"agent": agent, "instructions": instructions},
        context=asdict(context) if is_dataclass(context) else None,
    )
    return thread["thread_id"]


async def status(task_id: str) -> dict:
    """``{status: running|done|failed, agent, report, error, tool_calls, model_calls}``."""
    client = _client()
    thread = await client.threads.get(task_id)
    if (thread.get("metadata") or {}).get("kind") != "subagent":
        raise ValueError("not a subagent task")
    values = (await client.threads.get_state(task_id)).get("values") or {}
    raw = thread.get("status")
    if raw in ("busy", None) or (
        raw == "idle" and "report" not in values and "error" not in values
    ):
        state = "running"
    elif raw == "idle" and not values.get("error"):
        state = "done"
    else:
        state = "failed"
    return {"task_id": task_id, "status": state, **{k: values.get(k) for k in _FIELDS}}


_FIELDS = ("agent", "report", "error", "tool_calls", "model_calls")
