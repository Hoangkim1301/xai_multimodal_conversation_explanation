"""Optional RAGAS goal accuracy for the MMDocRAG generation run (issue #260, phase B). LLM-judged.

``goal_accuracy_ragas`` is RAGAS ``AgentGoalAccuracyWithoutReference`` over the transcript, judged
by ``JUDGE_INPROC_MODEL`` on the gateway (``judge_llm``). It is OFF by default and runs only with
``run --goal-accuracy``.

Dropped from phase B (user decisions, issue #260): RAGAS ``AnswerCorrectness`` (replaced by the
Langfuse "Check Correctness" gallery template, see ``mmdocrag_gallery``) and RAGAS
``NoiseSensitivity`` (one judge call per claim and passage, about 83% of the judge time; gold and
citation precision stay as the cheap retrieval-noise signals).

A metric that raises gives no score for that item and a ``judge error`` line in the reasons log,
never a pass. The metric object is injectable so tests run without a network.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.judge_inprocess import _append_reason, _input_fingerprint
from langfuse_eval.ragas_judges import _off_loop, judge_llm, ragas_messages

GOAL_SCORE = "goal_accuracy_ragas"


def _build_goal_metric() -> tuple[Any, str]:
    llm, model = judge_llm()
    from ragas.metrics.collections import AgentGoalAccuracyWithoutReference

    return AgentGoalAccuracyWithoutReference(llm=llm), model


def _question_of(input_payload: Any, output: Any) -> str:
    transcript = _as_map(_as_map(output).get("transcript"))
    turns = transcript.get("turns") or []
    if turns:
        return str(_as_map(turns[0]).get("user") or "")
    turns = _as_map(input_payload).get("turns") or []
    return str(_as_map(turns[0]).get("text") or "") if turns else ""


def _as_map(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def make_ragas_item_evaluator(
    *,
    goal: Any = None,
    reasons_path: Path | None = None,
) -> Any:
    """Item evaluator returning the optional goal accuracy score (metric injectable)."""
    model = "injected"
    if goal is None:
        goal, model = _build_goal_metric()

    def evaluate(
        *, input: Any, output: Any, expected_output: Any = None, **_: Any
    ) -> list[Evaluation]:
        question = _question_of(input, output)
        answer = str(_as_map(output).get("answer") or "")
        fingerprint = _input_fingerprint(input)
        results: list[Evaluation] = []

        def record(value: float | None, reason: str) -> None:
            usable = value is not None and not math.isnan(value)
            if usable:
                results.append(
                    Evaluation(
                        name=GOAL_SCORE, value=value, comment=f"model={model}; {reason}"[:500]
                    )
                )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "question": question[:200],
                        "answer": answer,
                        "judge": GOAL_SCORE,
                        "model": model,
                        "verdict": value if usable else None,
                        "reason": reason,
                    },
                )

        try:
            result = _off_loop(goal.score, user_input=ragas_messages(output))
            record(float(result.value), str(result.reason or ""))
        except Exception as exc:  # noqa: BLE001 - reported, not scored
            record(None, f"judge error: {exc}")
        return results

    return evaluate
