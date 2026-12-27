"""Tool approvals: HITL in local mode, refusal in hosted mode, only when a plugin gates a tool."""

import json

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from src.agent.approvals import RefuseGatedTools, approval_middleware
from src.agent.middleware import UNGUARDED_TOOLS, XAIToolGuard
from src.agent.plugins import Plugin, unguarded_tool_names


@tool
def danger(x: str) -> str:
    """Do something with side effects."""
    return x


def _plugin(**kwargs) -> Plugin:
    return Plugin(name="p", tools=[danger], **kwargs)


def test_no_approvals_adds_no_middleware():
    assert approval_middleware([_plugin()], mode="local") == []
    assert approval_middleware([], mode="hosted") == []


def test_local_mode_uses_the_human_in_the_loop_middleware():
    [mw] = approval_middleware([_plugin(approve=frozenset({"danger"}))], mode="local")
    assert isinstance(mw, HumanInTheLoopMiddleware)
    assert list(mw.interrupt_on) == ["danger"]
    assert mw.interrupt_on["danger"]["allowed_decisions"] == ["approve", "reject"]


def test_hosted_mode_is_the_default_and_refuses():
    [mw] = approval_middleware([_plugin(approve=frozenset({"danger"}))])
    assert isinstance(mw, RefuseGatedTools)


class _Request:
    def __init__(self, name: str) -> None:
        self.tool_call = {"name": name, "id": "c1", "args": {}}


def test_hosted_refusal_blocks_gated_calls_only():
    mw = RefuseGatedTools({"danger"})
    ran = []

    def handler(request):
        ran.append(request)
        return "ran"

    refused = mw.wrap_tool_call(_Request("danger"), handler)
    assert ran == []
    assert json.loads(refused.content)["status"] == "not_executed"
    assert refused.tool_call_id == "c1"
    assert mw.wrap_tool_call(_Request("other"), handler) == "ran"


async def test_hosted_refusal_async():
    mw = RefuseGatedTools({"danger"})

    async def handler(request):
        return "ran"

    assert json.loads((await mw.awrap_tool_call(_Request("danger"), handler)).content)["tool"]
    assert await mw.awrap_tool_call(_Request("other"), handler) == "ran"


def test_unguarded_plugins_extend_the_guard_set():
    assert unguarded_tool_names([_plugin()]) == frozenset()
    names = unguarded_tool_names([_plugin(unguarded=True)])
    assert names == {"danger"}
    guard = XAIToolGuard(names)
    assert guard.unguarded == UNGUARDED_TOOLS | {"danger"}
    assert XAIToolGuard().unguarded == UNGUARDED_TOOLS
