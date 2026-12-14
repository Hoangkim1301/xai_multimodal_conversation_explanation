"""RAGAS-judged generation scores for document answers (opt-in, needs the ``ragas`` extra).

Three scores, all judged by the same gateway model as ``ragas_judges`` (``judge_llm``):

* ``groundedness_passages_ragas``: RAGAS ``ResponseGroundedness`` with the passages the search
  tool returned (not the tool results as a whole) as the context. It reuses the existing
  groundedness metric; only the context is different. Skipped for abstentions, which make no
  claim to check, and for runs that returned no passage.
* ``context_precision_ragas``: RAGAS ``ContextPrecisionWithReference``, whether the retrieved
  passages are useful for the reference answer. Needs an item ``reference``.
* ``context_recall_ragas``: RAGAS ``ContextRecall``, whether the reference answer is supported by
  the retrieved passages. Needs an item ``reference``.

A metric that raises or returns NaN gives no score for that item and a ``judge error`` line in
the reasons log, never a pass.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse_eval.judge_inprocess import (
    _append_reason,
    _as_mapping,
    _input_fingerprint,
    extract_fields,
)
from langfuse_eval.rag_generation.metrics import Passage, collect_evidence
from langfuse_eval.ragas_judges import _off_loop, judge_llm

GROUNDEDNESS_SCORE = "groundedness_passages_ragas"
PRECISION_SCORE = "context_precision_ragas"
RECALL_SCORE = "context_recall_ragas"


def passage_contexts(passages: list[Passage]) -> list[str]:
    """The passages as RAGAS contexts; each keeps its number and file so a citation is checkable."""
    return [f"[{p.number}] {p.source}\n{p.text}" for p in passages]


def _build_rag_metrics() -> tuple[Any, Any, Any, str]:
    llm, model = judge_llm()
    from ragas.metrics.collections import (
        ContextPrecisionWithReference,
        ContextRecall,
        ResponseGroundedness,
    )

    return (
        ResponseGroundedness(llm=llm),
        ContextPrecisionWithReference(llm=llm),
        ContextRecall(llm=llm),
        model,
    )


def make_generation_ragas_item_evaluator(
    *,
    groundedness: Any = None,
    precision: Any = None,
    recall: Any = None,
    reasons_path: Path | None = None,
) -> Any:
    """Item evaluator returning the passage-grounded RAGAS scores. Metrics are injectable."""
    model = "injected"
    if groundedness is None or precision is None or recall is None:
        groundedness, precision, recall, model = _build_rag_metrics()

    def evaluate(
        *, input: Any, output: Any, expected_output: Any, metadata: Any, **kwargs: Any
    ) -> list[dict[str, Any]]:
        evidence = collect_evidence(output)
        if not evidence.passages:
            return []
        expected = _as_mapping(expected_output)
        question = extract_fields(input, output)[0]
        reference = expected.get("reference")
        contexts = passage_contexts(evidence.passages)
        fingerprint = _input_fingerprint(input)
        results: list[dict[str, Any]] = []

        def record(name: str, value: float | None, reason: str) -> None:
            usable = value is not None and not math.isnan(value)
            if usable:
                results.append(
                    {"name": name, "value": value, "comment": f"model={model}; {reason}"[:500]}
                )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "question": question[:200],
                        "answer": evidence.answer,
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

        if not evidence.abstained and evidence.answer.strip():
            run_metric(
                GROUNDEDNESS_SCORE,
                groundedness,
                response=evidence.answer,
                retrieved_contexts=contexts,
            )
        if reference and not evidence.abstained:
            run_metric(
                PRECISION_SCORE,
                precision,
                user_input=question,
                reference=str(reference),
                retrieved_contexts=contexts,
            )
            run_metric(
                RECALL_SCORE,
                recall,
                user_input=question,
                retrieved_contexts=contexts,
                reference=str(reference),
            )
        return results

    return evaluate
