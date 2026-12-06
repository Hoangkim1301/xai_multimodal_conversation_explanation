"""In-process RAGAS judges for the MMDocRAG generation run (issue #260, phase B). LLM-judged.

Three item scores, all judged by ``JUDGE_INPROC_MODEL`` on the gateway (``judge_llm``):

* ``correctness_ragas_fallback``: RAGAS ``AnswerCorrectness`` against the benchmark's gold answer,
  factuality only (weights 1.0 / 0.0, no embeddings). This is the FALLBACK for the Langfuse
  "Check Correctness" template, which could not be created here (no template prompt is available
  from the repo or the Langfuse API). Labelled as the fallback in every table.
* ``goal_accuracy_ragas``: RAGAS ``AgentGoalAccuracyWithoutReference`` over the transcript.
* ``noise_sensitivity_ragas``: RAGAS ``NoiseSensitivity`` (mode relevant) against the gold answer,
  with the passages the search returned as contexts. Only for turns that searched.

A metric that raises gives no score for that item and a ``judge error`` line in the reasons log,
never a pass. The metric objects are injectable so tests run without a network.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.judge_inprocess import _append_reason, _input_fingerprint
from langfuse_eval.rag_generation.metrics import collect_evidence
from langfuse_eval.rag_generation.ragas_scores import passage_contexts
from langfuse_eval.ragas_judges import _off_loop, judge_llm, ragas_messages

CORRECTNESS_SCORE = "correctness_ragas_fallback"
GOAL_SCORE = "goal_accuracy_ragas"
NOISE_SCORE = "noise_sensitivity_ragas"
CORRECTNESS_WEIGHTS = (1.0, 0.0)


def _build_metrics() -> tuple[Any, Any, Any, str]:
    llm, model = judge_llm()
    from ragas.metrics.collections import (
        AgentGoalAccuracyWithoutReference,
        AnswerCorrectness,
        NoiseSensitivity,
    )

    return (
        AnswerCorrectness(llm=llm, weights=list(CORRECTNESS_WEIGHTS)),
        AgentGoalAccuracyWithoutReference(llm=llm),
        NoiseSensitivity(llm=llm, mode="relevant"),
        model,
    )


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
    correctness: Any = None,
    goal: Any = None,
    noise: Any = None,
    reasons_path: Path | None = None,
) -> Any:
    """Item evaluator returning the three LLM-judged RAGAS scores (metrics injectable)."""
    model = "injected"
    if correctness is None or goal is None or noise is None:
        correctness, goal, noise, model = _build_metrics()

    def evaluate(*, input: Any, output: Any, expected_output: Any, **_: Any) -> list[Evaluation]:
        expected = _as_map(expected_output)
        question = _question_of(input, output)
        answer = str(_as_map(output).get("answer") or "")
        reference = str(expected.get("reference") or "")
        evidence = collect_evidence(output)
        contexts = passage_contexts(evidence.passages)
        fingerprint = _input_fingerprint(input)
        results: list[Evaluation] = []

        def record(name: str, value: float | None, reason: str) -> None:
            usable = value is not None and not math.isnan(value)
            if usable:
                results.append(
                    Evaluation(name=name, value=value, comment=f"model={model}; {reason}"[:500])
                )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "question": question[:200],
                        "answer": answer,
                        "passages": contexts,
                        "judge": name,
                        "model": model,
                        "verdict": value if usable else None,
                        "reason": reason,
                    },
                )

        def run_metric(name: str, metric: Any, **kwargs: Any) -> None:
            try:
                result = _off_loop(metric.score, **kwargs)
                record(name, float(result.value), str(result.reason or ""))
            except Exception as exc:  # noqa: BLE001 - reported, not scored
                record(name, None, f"judge error: {exc}")

        if reference and answer.strip():
            run_metric(
                CORRECTNESS_SCORE,
                correctness,
                user_input=question,
                response=answer,
                reference=reference,
            )
        run_metric(GOAL_SCORE, goal, user_input=ragas_messages(output))
        if reference and contexts and answer.strip():
            run_metric(
                NOISE_SCORE,
                noise,
                user_input=question,
                response=answer,
                reference=reference,
                retrieved_contexts=contexts,
            )
        return results

    return evaluate
