"""Shared RAGAS plumbing: the judge LLM, the message converter and the off-loop call.

Used only by the document-RAG generation scores (``rag_generation``). The XAI scenario scores no
longer use RAGAS: ``groundedness_ragas`` and ``goal_accuracy_ragas`` were retired in favour of the
Langfuse gallery judges (``gallery_xai``). Install with
``pip install "simxai-langfuse-eval[ragas]"`` and run ``pip check``.
"""

from __future__ import annotations

import json
import os
from typing import Any

from langfuse_eval.judge_inprocess import (
    DEFAULT_MODEL,
    MAX_TOKENS,
    RETRIES,
    _as_mapping,
)

RESULT_LIMIT = 1600


def ragas_messages(output_payload: Any) -> list[Any]:
    """The transcript as RAGAS messages: human, AI tool calls, tool results, AI answer."""
    from ragas.messages import AIMessage, HumanMessage, ToolCall, ToolMessage

    transcript = _as_mapping(_as_mapping(output_payload).get("transcript"))
    messages: list[Any] = []
    for turn in transcript.get("turns") or []:
        turn_map = _as_mapping(turn)
        messages.append(HumanMessage(content=str(turn_map.get("user") or "")))
        calls = [_as_mapping(c) for c in turn_map.get("tool_calls") or []]
        if calls:
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        ToolCall(name=str(c.get("name", "tool")), args=c.get("args") or {})
                        for c in calls
                    ],
                )
            )
            for call in calls:
                body = call.get("result") if call.get("error") is None else {"error": call["error"]}
                messages.append(ToolMessage(content=json.dumps(body, default=str)[:RESULT_LIMIT]))
        messages.append(AIMessage(content=str(turn_map.get("answer") or "")))
    return messages


def judge_llm() -> tuple[Any, str]:
    """The RAGAS judge LLM on the gateway and its model name (shared with generation metrics)."""
    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("RAGAS judges need LLM_BASE_URL and LLM_API_KEY in the environment")
    try:
        import instructor
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
    except ImportError as exc:
        raise RuntimeError(
            'RAGAS judges need the ragas extra: pip install "simxai-langfuse-eval[ragas]"'
        ) from exc
    model = os.environ.get("JUDGE_INPROC_MODEL", "").strip() or DEFAULT_MODEL
    client = AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=RETRIES)
    llm = llm_factory(model, client=client, mode=instructor.Mode.JSON, max_tokens=MAX_TOKENS)
    return llm, model


def _off_loop(fn: Any, **kwargs: Any) -> Any:
    """Call a sync RAGAS ``score`` on a fresh thread.

    The Langfuse experiment runs item evaluators inside an event loop, and RAGAS 0.4 refuses
    a sync ``score()`` there ("Cannot call sync score() from an async context").
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn, **kwargs).result()
