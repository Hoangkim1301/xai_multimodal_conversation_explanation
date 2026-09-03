from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from simxai_eval.contracts import NormalizedEvent
from simxai_eval.events import normalize_chunk


class InfrastructureFailure(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["timeout", "sdk_error"]
    message: str
    retryable: bool


class TurnObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    events: list[NormalizedEvent] = Field(default_factory=list)
    final_state: Any = Field(default_factory=dict)
    history: list[Any] = Field(default_factory=list)
    failure: InfrastructureFailure | None = None
    duration_ms: float = Field(ge=0)


async def async_enumerate(
    iterator: AsyncIterator[Any],
    start: int = 0,
) -> AsyncIterator[tuple[int, Any]]:
    index = start
    async for item in iterator:
        yield index, item
        index += 1


def _elapsed_ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000


def _thread_id(thread: Any) -> str:
    if isinstance(thread, Mapping):
        value = thread.get("thread_id")
    else:
        value = getattr(thread, "thread_id", None)
    if not isinstance(value, str) or not value:
        raise RuntimeError("LangGraph thread creation returned no thread_id")
    return value


class LangGraphObserver:
    def __init__(self, client: Any, assistant_id: str = "xai_agent") -> None:
        self.client = client
        self.assistant_id = assistant_id

    async def create_thread(self, metadata: dict[str, Any] | None = None) -> str:
        thread = await self.client.threads.create(metadata=metadata)
        return _thread_id(thread)

    async def delete_thread(self, thread_id: str) -> None:
        await self.client.threads.delete(thread_id)

    async def get_state(self, thread_id: str) -> Any:
        return await self.client.threads.get_state(thread_id)

    async def get_history(self, thread_id: str, limit: int = 100) -> list[Any]:
        history = await self.client.threads.get_history(
            thread_id=thread_id,
            limit=limit,
        )
        return list(history)

    async def run_turn(
        self,
        thread_id: str,
        text: str,
        timeout_seconds: float,
    ) -> TurnObservation:
        started = time.perf_counter()
        events: list[NormalizedEvent] = []
        failure: InfrastructureFailure | None = None
        stream = self.client.runs.stream(
            thread_id,
            self.assistant_id,
            input={"messages": [{"role": "human", "content": text}]},
            stream_mode=["messages", "updates", "custom"],
            config={"configurable": {"xai_thread_id": thread_id}},
        )

        async def consume() -> None:
            async for sequence, chunk in async_enumerate(stream, start=1):
                events.append(normalize_chunk(sequence, chunk, _elapsed_ms(started)))

        try:
            await asyncio.wait_for(consume(), timeout=timeout_seconds)
        except TimeoutError:
            failure = InfrastructureFailure(
                kind="timeout",
                message=f"LangGraph turn exceeded {timeout_seconds} seconds",
                retryable=True,
            )
        except Exception as exc:
            failure = InfrastructureFailure(
                kind="sdk_error",
                message=f"LangGraph stream failed: {type(exc).__name__}: {exc}",
                retryable=True,
            )

        final_state: Any = {}
        history: list[Any] = []
        try:
            final_state = await self.get_state(thread_id)
            history = await self.get_history(thread_id)
        except Exception as exc:
            state_message = f"LangGraph state capture failed: {type(exc).__name__}: {exc}"
            if failure is None:
                failure = InfrastructureFailure(
                    kind="sdk_error",
                    message=state_message,
                    retryable=True,
                )
            else:
                failure = failure.model_copy(
                    update={"message": f"{failure.message}; {state_message}"}
                )

        return TurnObservation(
            events=events,
            final_state=final_state,
            history=history,
            failure=failure,
            duration_ms=_elapsed_ms(started),
        )
