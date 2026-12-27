"""Tool approvals (docs/adr/0012): tools named in ``Plugin.approve`` need the user's yes.

With ``GUARD_TIER_MODE=local`` LangChain's ``HumanInTheLoopMiddleware`` pauses the run; the
frontend shows Allow/Deny on the tool card. In any other mode (``hosted``, the default) nobody is
there to answer, so the call is refused with a ToolMessage, as ``L2T`` does for a confirm.
"""

import json
import os
from collections.abc import Awaitable, Callable, Iterable

from langchain.agents.middleware import AgentMiddleware, HumanInTheLoopMiddleware
from langchain_core.messages import ToolMessage

from src.agent.plugins import Plugin

MODE_ENV = "GUARD_TIER_MODE"  # same switch as the L2T guard


class RefuseGatedTools(AgentMiddleware):
    """Hosted mode: answer a call of a gated tool with a refusal instead of running it."""

    def __init__(self, names: Iterable[str]) -> None:
        super().__init__()
        self.names = frozenset(names)

    def _refusal(self, request) -> ToolMessage | None:
        call = request.tool_call
        if call["name"] not in self.names:
            return None
        payload = {
            "status": "not_executed",
            "tool": call["name"],
            "reason": "needs the user's approval and none is available on this deployment",
            "instruction": "Do not retry. Tell the user plainly that the tool was not run.",
        }
        return ToolMessage(content=json.dumps(payload), tool_call_id=call["id"], name=call["name"])

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler: Callable[..., Awaitable[ToolMessage]]):
        return self._refusal(request) or await handler(request)


def approval_middleware(plugins: Iterable[Plugin], mode: str | None = None) -> list:
    """Approval middleware for the plugins' gated tools; empty when no plugin gates any."""
    names = frozenset().union(*(plugin.approve for plugin in plugins))
    if not names:
        return []
    if (mode or os.getenv(MODE_ENV, "hosted")).lower() == "local":
        decisions = {"allowed_decisions": ["approve", "reject"]}
        return [HumanInTheLoopMiddleware(interrupt_on={name: decisions for name in sorted(names)})]
    return [RefuseGatedTools(names)]
