import os
import subprocess
from pathlib import Path

import pytest
from langgraph_sdk import get_client
from simxai_eval.langgraph_observer import LangGraphObserver

pytestmark = pytest.mark.skipif(
    os.environ.get("SIMXAI_EVAL_LIVE") != "1",
    reason="set SIMXAI_EVAL_LIVE=1 to run against a live LangGraph server",
)


def _production_diff(repo_root: Path) -> str:
    result = subprocess.run(  # noqa: S607 — test invokes the trusted git binary from PATH.
        ["git", "diff", "--name-only", "--", "backend/src", "frontend/src"],  # noqa: S607 — trusted local test binary.
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


@pytest.mark.asyncio
async def test_live_observer_uses_public_server_without_source_mutation() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    before = _production_diff(repo_root)
    client = get_client(url=os.environ.get("SIMXAI_LANGGRAPH_URL", "http://127.0.0.1:8123"))
    observer = LangGraphObserver(client)
    thread_id = await observer.create_thread(metadata={"evaluation": "live-contract"})
    try:
        observation = await observer.run_turn(
            thread_id,
            "What can you explain?",
            timeout_seconds=60,
        )
        assert observation.events
        assert "messages" in observation.final_state["values"]
        assert observation.failure is None
    finally:
        await observer.delete_thread(thread_id)

    assert _production_diff(repo_root) == before
