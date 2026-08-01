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
async def test_upload_model_records_only_the_returned_model_id(tmp_path: Path) -> None:
    seen_body = b""

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        seen_body = await request.aread()
        return httpx.Response(
            200,
            json={
                "model_id": "model-1",
                "name": "fixture",
                "model_type": "classifier",
                "framework": "sklearn",
                "n_classes": 2,
                "classes": ["no", "yes"],
                "feature_names": ["age"],
            },
        )

    ownership = TestOwnership(run_id="run-2")
    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))
    path = tmp_path / "model.pkl"
    path.write_bytes(b"model")

    await client.upload_model(path, {"name": "fixture"}, ownership)

    assert b"simxai-eval-run-2-model.pkl" in seen_body
    assert json.dumps({"name": "fixture"}).encode() in seen_body
    assert ownership.model_ids == ["model-1"]
    await client.aclose()


@pytest.mark.asyncio
async def test_cleanup_deletes_only_recorded_owned_resources() -> None:
    requests: list[tuple[str, str]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path.startswith("/threads/"):
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(200, json={"model_id": "model-owned", "deleted": True})

    ownership = TestOwnership(
        run_id="run-3",
        model_ids=["model-owned"],
        instance_ids=["instance-owned"],
        thread_ids=[THREAD_ID],
    )
    client = EvalApiClient("http://test", transport=httpx.MockTransport(handler))

    await client.cleanup(ownership)

    assert requests == [
        ("DELETE", f"/threads/{THREAD_ID}/instance"),
        ("DELETE", "/models/model-owned"),
    ]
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
