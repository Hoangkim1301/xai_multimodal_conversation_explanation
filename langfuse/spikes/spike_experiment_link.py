"""Throwaway spike: can an SDK experiment run be tied to the agent trace by a metadata key?

Needs the traced LangGraph server (port 8123) and LANGFUSE_* set in this shell, then:
    python langfuse/spikes/spike_experiment_link.py

On Windows consoles set PYTHONIOENCODING=utf-8 first: `result.format()` prints emoji.

The task sends a unique case id as run metadata. The script then checks whether that id
shows up in the agent-side Langfuse observations, which is the fallback the spec uses if
a trace id cannot be injected.
"""

import uuid

from langfuse import Evaluation, get_client
from langgraph_sdk import get_client as get_langgraph_client
from spike_agent_trace import ASSISTANT_ID, LANGGRAPH_URL, find_in_observations

SEEN_CASE_IDS: list[str] = []


async def task(*, item, **kwargs):
    case_id = f"spike-case-{uuid.uuid4()}"
    SEEN_CASE_IDS.append(case_id)
    client = get_langgraph_client(url=LANGGRAPH_URL)
    thread = await client.threads.create()
    thread_id = thread["thread_id"]
    async for _event in client.runs.stream(
        thread_id,
        ASSISTANT_ID,
        input={"messages": [{"role": "human", "content": item["input"]}]},
        stream_mode=["updates"],
        context={"thread_id": thread_id},
        metadata={"langfuse_session_id": case_id, "eval_case_id": case_id},
    ):
        pass
    state = await client.threads.get_state(thread_id)
    messages = state["values"].get("messages", [])
    return {"case_id": case_id, "answer": str(messages[-1].get("content", "")) if messages else ""}


def answer_present(*, input, output, **kwargs):
    return Evaluation(name="spike_answer_present", value=1.0 if output["answer"] else 0.0)


def main() -> None:
    langfuse = get_client()
    result = langfuse.run_experiment(
        name="spike-experiment-link",
        data=[{"input": "Say hello in one short sentence."}],
        task=task,
        evaluators=[answer_present],
    )
    print(result.format())
    langfuse.flush()
    status, found = find_in_observations(SEEN_CASE_IDS[0])
    print(f"agent trace carries the case id: status={status} found={found}")


if __name__ == "__main__":
    main()
