"""Experiment evaluators for the generation scores (deterministic item scores and run means).

The item evaluator receives the same kwargs as the SIMXAI item evaluator (``input``, ``output``,
``expected_output``, ``metadata``). The run evaluator averages each item score name over the run.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langfuse_eval.rag_generation.metrics import generation_scores, run_means


def make_generation_item_evaluator() -> Any:
    def evaluate(*, output: Any, expected_output: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return generation_scores(output, expected_output)

    return evaluate


def make_generation_run_evaluator() -> Any:
    def evaluate(*, item_results: Sequence[Any], **kwargs: Any) -> list[dict[str, Any]]:
        per_item = []
        for result in item_results:
            evaluations = getattr(result, "evaluations", None) or []
            per_item.append(
                [
                    {"name": e.name, "value": e.value}
                    for e in evaluations
                    if isinstance(getattr(e, "value", None), (bool, int, float))
                ]
            )
        means = run_means(per_item)
        counts: dict[str, int] = {}
        for scores in per_item:
            for score in scores:
                counts[str(score["name"])] = counts.get(str(score["name"]), 0) + 1
        return [
            {
                "name": name,
                "value": value,
                "comment": f"mean over {counts[name]} of {len(per_item)} items that carry it",
            }
            for name, value in means.items()
        ]

    return evaluate
