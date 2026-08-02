import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from simxai_eval.api_client import EvalApiClient, TestOwnership


THREAD_ID = "019f9e11-df89-7483-bda9-47d0a42cb809"


@pytest.mark.asyncio
async def test_upload_instance_binds_the_langgraph_thread(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = await request.aread()
        return httpx.Response(
            200,
            json={
                "instance_id": "img-1",
                "type": "image",
                "original_name": "case.png",
                "thread_id": THREAD_ID,
            },
        )

    ownership = TestOwnership(run_id="run-1")
    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))
    path = tmp_path / "case.png"
    path.write_bytes(b"png")

    response = await client.upload_instance(path, THREAD_ID, ownership)

    assert response["thread_id"] == THREAD_ID
    assert seen["url"] == "http://test/upload/instance"
    assert THREAD_ID.encode() in seen["body"]
    assert b"simxai-eval-run-1-case.png" in seen["body"]
    assert ownership.instance_ids == ["img-1"]
    assert ownership.thread_ids == [THREAD_ID]
    await client.aclose()


@pytest.mark.asyncio
async def test_list_models_reads_the_existing_catalog() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/models"
        return httpx.Response(
            200,
            json={"models": [{"model_id": "model-1", "name": "Heart Risk"}]},
        )

    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))

    assert await client.list_models() == [{"model_id": "model-1", "name": "Heart Risk"}]
    await client.aclose()


@pytest.mark.asyncio
async def test_cleanup_deletes_only_recorded_owned_resources() -> None:
    requests: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        return httpx.Response(200, json={"deleted": True})

    ownership = TestOwnership(
        run_id="run-3",
        instance_ids=["instance-owned"],
        thread_ids=[THREAD_ID],
    )
    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))

    await client.cleanup(ownership)

    assert requests == [("DELETE", f"/threads/{THREAD_ID}/instance")]
    await client.aclose()


@pytest.mark.asyncio
async def test_owned_setup_cleans_up_after_case_failure() -> None:
    deleted: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        deleted.append(request.url.path)
        return httpx.Response(200, json={"deleted": True})

    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))

    with pytest.raises(RuntimeError, match="case failed"):
        async with client.owned_setup("run-4") as ownership:
            ownership.thread_ids.append(THREAD_ID)
            raise RuntimeError("case failed")

    assert deleted == [f"/threads/{THREAD_ID}/instance"]
    await client.aclose()
