from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
import json
import mimetypes
from pathlib import Path
import re
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict, Field


class TestOwnership(BaseModel):
    model_config = ConfigDict(extra="forbid")
    __test__ = False

    run_id: str
    model_ids: list[str] = Field(default_factory=list)
    instance_ids: list[str] = Field(default_factory=list)
    thread_ids: list[str] = Field(default_factory=list)


def _safe_component(value: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    if not sanitized:
        raise ValueError("Upload name component cannot be empty")
    return sanitized


def _owned_filename(path: Path, run_id: str) -> str:
    return f"simxai-eval-{_safe_component(run_id)}-{_safe_component(path.name)}"


class EvalApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 60,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            transport=transport,
            timeout=timeout_seconds,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def upload_model(
        self,
        path: Path,
        metadata: dict[str, Any],
        ownership: TestOwnership,
    ) -> dict[str, Any]:
        with path.open("rb") as stream:
            response = await self._client.post(
                "/upload",
                files={
                    "file": (
                        _owned_filename(path, ownership.run_id),
                        stream,
                        "application/octet-stream",
                    )
                },
                data={"metadata": json.dumps(metadata)},
            )
        response.raise_for_status()
        payload = response.json()
        model_id = payload.get("model_id")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("Model upload response is missing model_id")
        ownership.model_ids.append(model_id)
        return payload

    async def upload_training_data(
        self,
        model_id: str,
        path: Path,
        ownership: TestOwnership,
    ) -> dict[str, Any]:
        if model_id not in ownership.model_ids:
            raise ValueError("Cannot attach training data to an unowned model")
        with path.open("rb") as stream:
            response = await self._client.post(
                "/upload/training-data",
                files={
                    "file": (
                        _owned_filename(path, ownership.run_id),
                        stream,
                        "text/csv",
                    )
                },
                data={"model_id": model_id},
            )
        response.raise_for_status()
        return response.json()

    async def upload_instance(
        self,
        path: Path,
        thread_id: str,
        ownership: TestOwnership,
        instance_type: str = "auto",
    ) -> dict[str, Any]:
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as stream:
            response = await self._client.post(
                "/upload/instance",
                files={
                    "file": (
                        _owned_filename(path, ownership.run_id),
                        stream,
                        media_type,
                    )
                },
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
        ownership.instance_ids.append(instance_id)
        if thread_id not in ownership.thread_ids:
            ownership.thread_ids.append(thread_id)
        return payload

    async def get_thread_instance(self, thread_id: str) -> dict[str, Any] | None:
        response = await self._client.get(f"/threads/{thread_id}/instance")
        response.raise_for_status()
        return response.json()

    async def cleanup(self, ownership: TestOwnership) -> None:
        failures: list[str] = []
        for thread_id in reversed(list(dict.fromkeys(ownership.thread_ids))):
            response = await self._client.delete(f"/threads/{thread_id}/instance")
            if response.status_code not in {200, 404}:
                failures.append(
                    f"thread {thread_id}: HTTP {response.status_code} {response.text}"
                )
        for model_id in reversed(list(dict.fromkeys(ownership.model_ids))):
            response = await self._client.delete(f"/models/{model_id}")
            if response.status_code not in {200, 404}:
                failures.append(
                    f"model {model_id}: HTTP {response.status_code} {response.text}"
                )
        if failures:
            raise RuntimeError("Evaluation cleanup failed: " + "; ".join(failures))

    @asynccontextmanager
    async def owned_setup(self, run_id: str) -> AsyncIterator[TestOwnership]:
        ownership = TestOwnership(run_id=run_id)
        try:
            yield ownership
        finally:
            await self.cleanup(ownership)
