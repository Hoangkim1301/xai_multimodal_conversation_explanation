"""Eval-only driver: run the real SIMXAI agent graph in-process and log every document search.

Started by ``langfuse_eval`` as ``python -m langfuse_eval.rag_retrieval.agent_driver --scope S``
with the working directory set to ``backend/`` (the same way ``RetrievalServer`` starts
``src.rag.retrieval_eval``). ``langfuse_eval`` itself never imports backend code.

Protocol: one JSON question per stdin line (``question_id``, ``type``, ``question``); one JSON
record per stdout line, written as each question finishes. Logs go to stderr.

The only eval hook is ``src.rag.service.retrieve``, wrapped in this process: the search scope is
replaced by the eval scope ``S`` and every ranked chunk the retriever returns is captured
(``retrieve`` is the single retrieval entry; ``search_passages`` calls it through the module
global, so the wrapper is seen). The agent, its prompts, its tools and its retrieval settings are
untouched. The returned chunks are what the retriever ranked; the agent shows the model only the
first ``shown`` of them (token budget), which the record also keeps.

A question runs in its own daemon thread with a timeout. Captured searches go into a list held in
a ContextVar that the question thread sets before invoking the graph; the search pool copies the
context, so a timed-out question's late searches land in its own list and never in the next one.
"""

from __future__ import annotations

import argparse
import contextvars
import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

SEARCH_TOOL = "search_documents"
ANSWER_HEAD_CHARS = 300

_CAPTURE: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "rag_eval_capture", default=None
)


def install_retrieval_capture(scope_label: str) -> None:
    """Point every search at ``scope_label`` and record what the retriever returned."""
    from src.rag import service
    from src.rag.core.types import Scope
    from src.rag.retrieval_eval import chunk_payload

    original = service.retrieve

    def capturing_retrieve(query: str, config: Any) -> tuple[list, str]:
        scoped = replace(config, scope=Scope.for_model(scope_label))
        started = time.perf_counter()
        chunks, mode = original(query, scoped)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 2)
        sink = _CAPTURE.get()
        if sink is not None:
            store = service.runtime().store
            markdown: dict[str, str | None] = {}
            payload = []
            for chunk in chunks:
                if chunk.document_id not in markdown:
                    record = store.get(chunk.document_id)
                    markdown[chunk.document_id] = record.markdown if record else None
                payload.append(chunk_payload(chunk, markdown[chunk.document_id]))
            sink.append(
                {"query": query, "mode": mode, "chunks": payload, "retrieval_ms": retrieval_ms}
            )
        return chunks, mode

    service.retrieve = capturing_retrieve


def captured_only(captured: list[dict]) -> list[dict]:
    """Searches known only from the retrieval capture (no tool result): timeouts and errors."""
    return [
        {
            "query": c["query"],
            "mode": c.get("mode"),
            "chunks": c.get("chunks", []),
            "shown": None,
            "shown_is_prefix": None,
            "error": None,
            "retrieval_ms": c.get("retrieval_ms"),
            "result_text": None,
        }
        for c in captured
    ]


def usage_totals(messages: list) -> dict[str, Any]:
    """Provider-reported tokens summed over the turn's model calls.

    ``reported`` is false when no model call carried ``usage_metadata``; the counts are then None.
    """
    from langchain_core.messages import AIMessage

    input_tokens = output_tokens = 0
    calls = reported = 0
    for message in messages:
        if not isinstance(message, AIMessage):
            continue
        calls += 1
        usage = getattr(message, "usage_metadata", None)
        if usage:
            reported += 1
            input_tokens += int(usage.get("input_tokens") or 0)
            output_tokens += int(usage.get("output_tokens") or 0)
    return {
        "input_tokens": input_tokens if reported else None,
        "output_tokens": output_tokens if reported else None,
        "llm_calls": calls,
        "reported": reported > 0,
    }


def _tool_queries(messages: list) -> dict[str, str]:
    """tool_call id -> the query argument, for every search call the model made."""
    queries: dict[str, str] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            if call.get("name") == SEARCH_TOOL:
                queries[call.get("id", "")] = str((call.get("args") or {}).get("query", ""))
    return queries


def searches_of(messages: list, captured: list[dict]) -> list[dict]:
    """One entry per search tool result, in order: query, ranked chunks, shown count, error."""
    from langchain_core.messages import ToolMessage

    queries = _tool_queries(messages)
    unmatched = list(captured)
    searches = []
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != SEARCH_TOOL:
            continue
        query = queries.get(message.tool_call_id, "")
        match = next((c for c in unmatched if c["query"] == query), None)
        if match is not None:
            unmatched.remove(match)
        artifact = message.artifact if isinstance(message.artifact, dict) else None
        shown_ids = [p.get("chunk_id") for p in (artifact or {}).get("passages", [])]
        ranked_ids = [c.get("chunk_id") for c in (match or {}).get("chunks", [])]
        searches.append(
            {
                "query": query,
                "mode": (match or {}).get("mode") or (artifact or {}).get("mode"),
                "chunks": (match or {}).get("chunks", []),
                "shown": len(shown_ids),
                "shown_is_prefix": ranked_ids[: len(shown_ids)] == shown_ids,
                "error": None if artifact is not None else str(message.content)[:300],
                "retrieval_ms": (match or {}).get("retrieval_ms"),
                # The tool text the model read, numbered passages included (eval scoring only).
                "result_text": str(message.content),
            }
        )
    return searches


def final_answer(messages: list) -> str:
    from langchain_core.messages import AIMessage

    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return message.text if hasattr(message, "text") else str(message.content)
    return ""


def tool_call_counts(messages: list) -> dict[str, int]:
    counts: dict[str, int] = {}
    for message in messages:
        for call in getattr(message, "tool_calls", None) or []:
            name = str(call.get("name"))
            counts[name] = counts.get(name, 0) + 1
    return counts


def run_question(
    invoke: Callable[[str, str], list],
    question: dict[str, Any],
    timeout_s: float,
) -> dict[str, Any]:
    """Run one question as a fresh thread. Never raises: failures and timeouts become records."""
    captured: list[dict] = []
    outcome: dict[str, Any] = {}

    def target() -> None:
        token = _CAPTURE.set(captured)
        try:
            outcome["messages"] = invoke(question["question"], question["question_id"])
        except Exception as exc:  # the record carries the error; the next question still runs
            outcome["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            _CAPTURE.reset(token)

    started = time.perf_counter()
    worker = threading.Thread(target=target, daemon=True, name=f"q-{question['question_id']}")
    worker.start()
    worker.join(timeout_s)
    record: dict[str, Any] = {
        "question_id": question["question_id"],
        "type": question.get("type", ""),
        "question": question["question"],
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if worker.is_alive():
        record.update(status="timeout", error=f"no answer within {timeout_s:g} s")
        record["searches"] = captured_only(list(captured))
        return record
    if "error" in outcome:
        record.update(status="error", error=outcome["error"])
        record["searches"] = captured_only(list(captured))
        return record
    messages = outcome.get("messages", [])
    answer = final_answer(messages)
    record.update(
        status="ok" if answer.strip() else "empty",
        error=None,
        searches=searches_of(messages, captured),
        tool_calls=tool_call_counts(messages),
        answer_chars=len(answer),
        answer_head=answer[:ANSWER_HEAD_CHARS],
        answer=answer,
        usage=usage_totals(messages),
    )
    record["retrieval_s"] = round(
        sum(float(s.get("retrieval_ms") or 0.0) for s in record["searches"]) / 1000, 6
    )
    return record


def make_invoke(graph: Any) -> Callable[[str, str], list]:
    from langchain_core.messages import HumanMessage
    from src.agent.context import XAIContext

    def invoke(question: str, question_id: str) -> list:
        thread_id = f"rag-eval-{question_id}-{time.time_ns()}"
        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config={"configurable": {"thread_id": thread_id}},
            context=XAIContext(thread_id=thread_id),
        )
        return list(result.get("messages", []))

    return invoke


def serve(lines: Iterable[str], write: Callable[[str], None], invoke, timeout_s: float) -> None:
    for line in lines:
        if not line.strip():
            continue
        question = json.loads(line)
        write(json.dumps(run_question(invoke, question, timeout_s), ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m langfuse_eval.rag_retrieval.agent_driver")
    parser.add_argument("--scope", required=True, help="Eval scope every search is pointed at.")
    parser.add_argument("--timeout-s", type=float, default=300.0)
    args = parser.parse_args(argv)

    # Protocol on the original stdout; anything else that prints goes to stderr.
    protocol = sys.stdout
    sys.stdout = sys.stderr

    install_retrieval_capture(args.scope)
    from src.agent.graph import graph

    def write(text: str) -> None:
        protocol.write(text)
        protocol.flush()

    serve(sys.stdin, write, make_invoke(graph), args.timeout_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
