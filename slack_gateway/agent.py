"""Calls the SIMXAI agent on the LangGraph server."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
from langgraph_sdk import get_client

from .formatting import final_reply, new_messages, tool_images


@dataclass(frozen=True)
class AgentTurn:
    text: str
    images: list[tuple[str, bytes]]


class AgentClient:
    """One agent turn per call; same run shape as the web UI (context + Langfuse session)."""

    def __init__(self, url: str, assistant_id: str) -> None:
        self._url = url.rstrip("/")
        self._assistant_id = assistant_id
        self._client = get_client(url=self._url, timeout=600)

    async def check_server(self) -> None:
        """Raise ``RuntimeError`` with a clear message when the server is unreachable."""
        try:
            async with httpx.AsyncClient(timeout=5) as http:
                response = await http.get(f"{self._url}/ok")
                response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"LangGraph server not reachable at {self._url} ({exc}). Start the system first."
            ) from exc

    async def thread_exists(self, thread_id: str) -> bool:
        try:
            await self._client.threads.get(thread_id)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return False
            raise
        return True

    async def ask(self, thread_id: str, text: str) -> AgentTurn:
        await self._client.threads.create(thread_id=thread_id, if_exists="do_nothing")
        state: dict[str, Any] = await self._client.runs.wait(
            thread_id,
            self._assistant_id,
            input={"messages": [{"type": "human", "content": text}]},
            context={"thread_id": thread_id},
            metadata={"langfuse_session_id": thread_id},
        )
        produced = new_messages(state.get("messages", []))
        return AgentTurn(text=final_reply(produced), images=tool_images(produced))
