"""Throwaway spike: does a chat through the LangGraph server produce a labelled Langfuse trace?

Start the LangGraph server (port 8123) with LANGFUSE_* set, then run:
    python langfuse/spikes/spike_agent_trace.py --via none|metadata|config [--no-lookup]

--via picks how the session label is sent: not at all, as run metadata, or inside the run
config. The script prints the reply, the elapsed time, and whether the label (or, for
--via none, the thread id) appears in recent Langfuse observations.
"""

import argparse
import asyncio
import os
import time
import uuid

import httpx
from langgraph_sdk import get_client

LANGGRAPH_URL = "http://localhost:8123"
ASSISTANT_ID = "xai_agent"


async def run_chat(via: str, label: str, text: str) -> tuple[str, str]:
    client = get_client(url=LANGGRAPH_URL)
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    labels = {"langfuse_session_id": label, "langfuse_tags": ["spike", via]}
    extra: dict = {}
    if via == "metadata":
        extra["metadata"] = labels
    elif via == "config":
        extra["config"] = {"metadata": labels}
    async for _event in client.runs.stream(
        thread_id,
        ASSISTANT_ID,
        input={"messages": [{"role": "human", "content": text}]},
        stream_mode=["updates"],
        context={"thread_id": thread_id},
        **extra,
    ):
        pass
    state = await client.threads.get_state(thread_id)
    messages = state["values"].get("messages", [])
    reply = str(messages[-1].get("content", "")) if messages else ""
    return thread_id, reply


def find_in_observations(needle: str, wait_seconds: int = 30) -> tuple[int, bool]:
    host = os.environ["LANGFUSE_HOST"].rstrip("/")
    auth = (os.environ["LANGFUSE_PUBLIC_KEY"], os.environ["LANGFUSE_SECRET_KEY"])
    deadline = time.monotonic() + wait_seconds
    status = 0
    while time.monotonic() < deadline:
        response = httpx.get(
            f"{host}/api/public/v2/observations", params={"limit": 100}, auth=auth, timeout=30
        )
        status = response.status_code
        if status == 200 and needle in response.text:
            return status, True
        time.sleep(3)
    return status, False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--via", choices=["none", "metadata", "config"], default="none")
    parser.add_argument("--no-lookup", action="store_true")
    args = parser.parse_args()

    label = f"spike-{args.via}-{uuid.uuid4()}"
    started = time.monotonic()
    thread_id, reply = asyncio.run(run_chat(args.via, label, "Say hello in one short sentence."))
    elapsed = time.monotonic() - started
    print(f"thread_id={thread_id}")
    print(f"label={label}")
    print(f"elapsed_seconds={elapsed:.1f}")
    print(f"reply={reply[:200]!r}")

    if args.no_lookup:
        return
    needle = thread_id if args.via == "none" else label
    status, found = find_in_observations(needle)
    print(f"langfuse_http_status={status} searched_for={needle} found={found}")


if __name__ == "__main__":
    main()
