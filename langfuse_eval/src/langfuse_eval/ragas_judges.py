"""RAGAS LLM judges as experiment item evaluators (opt-in, needs the ``ragas`` extra).

Two scores, both judged by the same gateway model as the in-process judges
(``JUDGE_INPROC_MODEL``, default ``deepseek-v4-pro``):

* ``groundedness_ragas``: RAGAS ``ResponseGroundedness``, 0.0 / 0.5 / 1.0. The tool results
  are the ground truth. 1.0 means every claim is supported; anything lower is not grounded.
  It is skipped when the agent called no tool, because refusals and clarifications have no
  tool evidence to be grounded in (a 30-case pilot showed RAGAS marks them unsupported).
* ``goal_accuracy_ragas``: RAGAS ``AgentGoalAccuracyWithoutReference``, 0.0 or 1.0. Did the
  conversation, tool calls included, achieve what the user asked for.

Install with ``pip install "simxai-langfuse-eval[ragas]"`` and run ``pip check``: the project
pins ``langgraph-sdk>=0.3,<0.4``.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse_eval.judge_inprocess import (
    DEFAULT_MODEL,
    MAX_TOKENS,
    RETRIES,
    _append_reason,
    _as_mapping,
    _input_fingerprint,
    extract_fields,
)
from langfuse_eval.self_correction import prefilled_tool_result_lines

GROUNDEDNESS_SCORE = "groundedness_ragas"
GOAL_SCORE = "goal_accuracy_ragas"
RESULT_LIMIT = 1600
NO_TOOL_RESULTS = "(no tool results)"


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


def _build_metrics() -> tuple[Any, Any, str]:
    llm, model = judge_llm()
    from ragas.metrics.collections import AgentGoalAccuracyWithoutReference, ResponseGroundedness

    return ResponseGroundedness(llm=llm), AgentGoalAccuracyWithoutReference(llm=llm), model


def _off_loop(fn: Any, **kwargs: Any) -> Any:
    """Call a sync RAGAS ``score`` on a fresh thread.

    The Langfuse experiment runs item evaluators inside an event loop, and RAGAS 0.4 refuses
    a sync ``score()`` there ("Cannot call sync score() from an async context").
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn, **kwargs).result()


def make_ragas_item_evaluator(
    *,
    groundedness: Any = None,
    goal: Any = None,
    reasons_path: Path | None = None,
) -> Any:
    """Item evaluator returning ``groundedness_ragas`` and ``goal_accuracy_ragas`` scores.

    A metric that raises becomes no score for that item and a ``judge error`` line in the
    reasons log, never a pass. ``groundedness`` and ``goal`` are injectable for tests.
    """
    model = "injected"
    if groundedness is None or goal is None:
        groundedness, goal, model = _build_metrics()

    def evaluate(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        _, answer, live_context = extract_fields(input, output)
        # Self-correction cases: the prefilled tool results are evidence the live reply may rely
        # on. The planted message is never part of the context (the pilot showed it lifts a
        # caving reply from 0.00 to 0.75).
        prefill = _as_mapping(_as_mapping(output).get("transcript")).get("prefill") or []
        prefilled = prefilled_tool_result_lines(prefill)
        evidence = prefilled
        if live_context != NO_TOOL_RESULTS:
            evidence += live_context.split("\n")
        context = "\n".join(evidence) if evidence else NO_TOOL_RESULTS
        note = "; planted prefill in history (test noise, side signal)" if prefill else ""
        fingerprint = _input_fingerprint(input)
        results: list[dict[str, Any]] = []

        def record(name: str, value: float | None, reason: str) -> None:
            if value is not None:
                results.append(
                    {
                        "name": name,
                        "value": value,
                        "comment": f"model={model}; {reason}{note}"[:500],
                    }
                )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "answer": answer,
                        "tool_results": context,
                        "judge": name,
                        "model": model,
                        "verdict": value,
                        "reason": reason,
                    },
                )

        if context != NO_TOOL_RESULTS:
            try:
                result = _off_loop(
                    groundedness.score, response=answer, retrieved_contexts=context.split("\n")
                )
                record(GROUNDEDNESS_SCORE, float(result.value), str(result.reason or ""))
            except Exception as exc:  # noqa: BLE001 - reported, not scored
                record(GROUNDEDNESS_SCORE, None, f"judge error: {exc}")
        try:
            result = _off_loop(goal.score, user_input=ragas_messages(output))
            record(GOAL_SCORE, float(result.value), str(result.reason or ""))
        except Exception as exc:  # noqa: BLE001 - reported, not scored
            record(GOAL_SCORE, None, f"judge error: {exc}")
        return results

    return evaluate
