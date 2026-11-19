import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from simxai_eval.langgraph_observer import LangGraphObserver


class FakeRuns:
    def __init__(self, chunks: list[Any] | None = None) -> None:
        self.chunks = chunks or []
        self.last_stream_mode: list[str] | None = None
        self.last_context: dict[str, Any] | None = None
        self.last_kwargs: dict[str, Any] = {}
        self.last_input: dict[str, Any] | None = None

    async def stream(
        self,
        thread_id: str,
        assistant_id: str,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        self.last_stream_mode = kwargs["stream_mode"]
        self.last_context = kwargs["context"]
        self.last_kwargs = kwargs
        self.last_input = kwargs["input"]
        for chunk in self.chunks:
            yield chunk


class HangingRuns(FakeRuns):
    async def stream(
        self,
        thread_id: str,
        assistant_id: str,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        self.last_stream_mode = kwargs["stream_mode"]
        yield SimpleNamespace(event="custom", data={"step": "started"})
        await asyncio.Event().wait()
        yield SimpleNamespace(event="custom", data={"step": "unreachable"})


class FakeThreads:
    def __init__(self) -> None:
        self.get_state_calls: list[str] = []
        self.deleted: list[str] = []

    async def create(self, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"thread_id": "thread-created", "metadata": metadata or {}}

    async def get_state(self, thread_id: str) -> dict[str, Any]:
        self.get_state_calls.append(thread_id)
        return {"values": {"messages": []}}

    async def get_history(self, thread_id: str, *, limit: int) -> list[dict[str, Any]]:
        return [{"thread_id": thread_id, "limit": limit}]

    async def delete(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


class FakeLangGraphClient:
    def __init__(self, runs: FakeRuns | None = None) -> None:
        self.runs = runs or FakeRuns(
            [SimpleNamespace(event="updates", data={"agent": {"messages": []}})]
        )
        self.threads = FakeThreads()


@pytest.mark.asyncio
async def test_observer_requests_existing_stream_modes() -> None:
    fake = FakeLangGraphClient()
    observer = LangGraphObserver(fake, assistant_id="xai_agent")

    observation = await observer.run_turn(
        "thread-1",
        "Explain this",
        timeout_seconds=30,
    )

    assert fake.runs.last_stream_mode == ["messages", "updates", "custom"]
    assert fake.runs.last_context == {"thread_id": "thread-1"}
    # The server rejects a run that sets both `configurable` and `context`.
    assert "config" not in fake.runs.last_kwargs
    assert fake.runs.last_input == {"messages": [{"role": "human", "content": "Explain this"}]}
    assert fake.threads.get_state_calls == ["thread-1"]
    assert observation.failure is None
    assert observation.events[0].event_type == "updates"


@pytest.mark.asyncio
async def test_timeout_retains_partial_events_and_fetches_state() -> None:
    fake = FakeLangGraphClient(HangingRuns())
    observer = LangGraphObserver(fake)

    observation = await observer.run_turn(
        "thread-1",
        "Explain this",
        timeout_seconds=0.01,
    )

    assert [event.sequence for event in observation.events] == [1]
    assert observation.failure is not None
    assert observation.failure.kind == "timeout"
    assert fake.threads.get_state_calls == ["thread-1"]


@pytest.mark.asyncio
async def test_observer_creates_and_deletes_only_requested_thread() -> None:
    fake = FakeLangGraphClient()
    observer = LangGraphObserver(fake)

    thread_id = await observer.create_thread(metadata={"eval_run_id": "run-1"})
    await observer.delete_thread(thread_id)

    assert thread_id == "thread-created"
    assert fake.threads.deleted == ["thread-created"]
