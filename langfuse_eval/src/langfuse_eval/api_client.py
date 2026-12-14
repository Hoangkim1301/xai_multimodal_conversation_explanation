"""Minimal service clients for the evaluation runner.

``RunnerClient`` bundles the FastAPI endpoints (httpx) and the LangGraph SDK
thread/stream wrappers the runner needs. The FastAPI request/response handling
is ported from ``evaluation/src/simxai_eval/api_client.py`` (read-only source)
and the graph wrappers mirror ``evaluation/src/simxai_eval/langgraph_observer.py``;
the old ownership registry is replaced by thread-scoped cleanup.
"""

from __future__ import annotations

import mimetypes
from collections.abc import AsyncIterator
from typing import Any

import httpx


def thread_id_of(thread: Any) -> str:
    """Extract the thread id from a ``threads.create`` result."""
    if isinstance(thread, dict):
        value = thread.get("thread_id")
    else:
        value = getattr(thread, "thread_id", None)
    if not isinstance(value, str) or not value:
        raise ValueError("Thread creation response is missing thread_id")
    return value


def state_messages(state: Any) -> list[Any]:
    """Messages of a ``threads.get_state`` result; mirrors the old observer."""
    values = state.get("values", {}) if isinstance(state, dict) else getattr(state, "values", {})
    messages = (
        values.get("messages", []) if isinstance(values, dict) else getattr(values, "messages", [])
    )
    return list(messages or [])


class RunnerClient:
    """The FastAPI client and the LangGraph SDK wrappers behind one interface."""

    def __init__(
        self,
        *,
        api: Any,
        graph: Any,
        assistant_id: str = "xai_agent",
        prompt_label: str | None = None,
    ) -> None:
        """``api`` is an object exposing ``get_models``/``upload_instance``/
        ``delete_thread_instance`` (``FastApiClient``); ``graph`` is the
        LangGraph SDK client. ``prompt_label`` selects the Langfuse version of the agent's
        system prompt for every run (run context ``prompt_label``); ``None`` keeps
        ``production``."""
        self._api = api
        self._graph = graph
        self._assistant_id = assistant_id
        self._prompt_label = prompt_label

    async def aclose(self) -> None:
        close = getattr(self._api, "aclose", None)
        if callable(close):
            await close()

    # -- FastAPI ----------------------------------------------------------------

    async def get_models(self) -> list[dict[str, Any]]:
        return await self._api.get_models()

    async def upload_instance(
        self,
        *,
        filename: str,
        content: bytes,
        thread_id: str,
        instance_type: str = "auto",
        media_type: str | None = None,
    ) -> dict[str, Any]:
        return await self._api.upload_instance(
            filename=filename,
            content=content,
            thread_id=thread_id,
            instance_type=instance_type,
            media_type=media_type,
        )

    async def delete_thread_instance(self, thread_id: str) -> None:
        await self._api.delete_thread_instance(thread_id)

    # -- LangGraph SDK ----------------------------------------------------------

    async def create_thread(self, prefill_messages: list[dict[str, Any]] | None = None) -> str:
        """A fresh thread; with ``prefill_messages`` it is seeded in the same call.

        The seed needs the graph id (a bare thread has no graph, so a later state update
        fails) and is attributed to the ``agent`` node, which leaves the thread ready for a
        fresh user turn. Both facts were verified against the live server.
        """
        if not prefill_messages:
            return thread_id_of(await self._graph.threads.create())
        thread = await self._graph.threads.create(
            graph_id=self._assistant_id,
            supersteps=[
                {"updates": [{"values": {"messages": prefill_messages}, "as_node": "agent"}]}
            ],
        )
        return thread_id_of(thread)

    async def get_state(self, thread_id: str) -> Any:
        return await self._graph.threads.get_state(thread_id)

    async def delete_thread(self, thread_id: str) -> None:
        await self._graph.threads.delete(thread_id)

    def runs_stream(
        self,
        thread_id: str,
        text: str,
        *,
        metadata: dict[str, Any] | None = None,
        available_model_ids: list[str] | None = None,
    ) -> AsyncIterator[Any]:
        """The real SSE path; the runner consumes it for timing only.

        ``metadata`` carries the run labels (``langfuse_session_id`` becomes the
        Langfuse Session; ``langfuse_tags`` the trace tags), verified in the
        Plan 1 spikes.

        ``available_model_ids`` limits the models the agent can see and use in this run (run
        context ``available_model_ids``); ``None`` leaves every registered model available.
        """
        context: dict[str, Any] = {"thread_id": thread_id}
        if available_model_ids is not None:
            context["available_model_ids"] = list(available_model_ids)
        if self._prompt_label:
            context["prompt_label"] = self._prompt_label
        stream = self._graph.runs.stream(
            thread_id,
            self._assistant_id,
            input={"messages": [{"role": "human", "content": text}]},
            stream_mode=["messages", "updates", "custom"],
            context=context,
            **({"metadata": metadata} if metadata else {}),
        )
        return stream


class FastApiClient:
    """Minimal httpx client for the FastAPI surface.

    Ported from evaluation/src/simxai_eval/api_client.py: the same endpoints and
    response checks, minus the ownership registry (the runner cleans up
    thread-scoped instead of tracking instance ids per run).
    """

    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            transport=transport,
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def get_models(self) -> list[dict[str, Any]]:
        response = await self._client.get("/models")
        response.raise_for_status()
        payload = response.json()
        models = payload.get("models")
        if not isinstance(models, list):
            raise ValueError("Model catalog response is missing a models list")
        return [item for item in models if isinstance(item, dict)]

    async def upload_instance(
        self,
        *,
        filename: str,
        content: bytes,
        thread_id: str,
        instance_type: str = "auto",
        media_type: str | None = None,
    ) -> dict[str, Any]:
        media = media_type or mimetypes.guess_type(filename)[0] or "application/octet-stream"
        response = await self._client.post(
            "/upload/instance",
            files={"file": (filename, content, media)},
            data={"instance_type": instance_type, "thread_id": thread_id},
        )
        response.raise_for_status()
        payload = response.json()
        instance_id = payload.get("instance_id")
        returned_thread_id = payload.get("thread_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ValueError("Instance upload response is missing instance_id")
        if returned_thread_id != thread_id:
            raise ValueError("Instance upload response has the wrong thread_id")
        return payload

    async def delete_thread_instance(self, thread_id: str) -> None:
        response = await self._client.delete(f"/threads/{thread_id}/instance")
        if response.status_code not in {200, 404}:
            raise RuntimeError(f"thread {thread_id}: HTTP {response.status_code} {response.text}")
