"""Passage-grounded RAGAS scores and the experiment wrappers, with fake metrics (no network)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("ragas")

from langfuse_eval.rag_generation import ragas_scores as rs  # noqa: E402
from langfuse_eval.rag_generation.experiment import (  # noqa: E402
    make_generation_item_evaluator,
    make_generation_run_evaluator,
)
from langfuse_eval.rag_generation.metrics import Passage  # noqa: E402

SEARCH_RAW = (
    "Document search (mode: hybrid).\n\n"
    "[1] zephyr_handbook.md, section 2 Calibration > 2.1 Warm-up (chars 0-80)\n"
    "Power the Zephyr T3 for 30 minutes before a calibration run."
)
OUTPUT = {
    "transcript": {
        "turns": [
            {
                "user": "How long should the warm-up be?",
                "answer": "It is 30 minutes [1].",
                "tool_calls": [
                    {
                        "name": "search_documents",
                        "args": {"query": "warm"},
                        "result": {"raw": SEARCH_RAW},
                    }
                ],
            }
        ]
    }
}
INPUT = {"turns": [{"text": "How long should the warm-up be?"}]}
EXPECTED = {
    "expected_source": "document",
    "answerable": True,
    "gold_documents": ["zephyr_handbook.md"],
    "reference": "Warm up for 30 minutes.",
}


class Fake:
    def __init__(self, value: float | Exception) -> None:
        self.value = value
        self.kwargs: dict = {}

    def score(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.value, Exception):
            raise self.value
        return SimpleNamespace(value=self.value, reason="because")


def _evaluate(grounded, precision, recall, output=OUTPUT, expected=EXPECTED):
    evaluate = rs.make_generation_ragas_item_evaluator(
        groundedness=grounded, precision=precision, recall=recall
    )
    return evaluate(input=INPUT, output=output, expected_output=expected, metadata={})


def test_all_three_scores_use_the_retrieved_passages_as_context() -> None:
    grounded, precision, recall = Fake(1.0), Fake(0.5), Fake(0.0)
    scores = _evaluate(grounded, precision, recall)
    assert [(s["name"], s["value"]) for s in scores] == [
        ("groundedness_passages_ragas", 1.0),
        ("context_precision_ragas", 0.5),
        ("context_recall_ragas", 0.0),
    ]
    assert grounded.kwargs["response"] == "It is 30 minutes [1]."
    assert grounded.kwargs["retrieved_contexts"] == [
        "[1] zephyr_handbook.md\nPower the Zephyr T3 for 30 minutes before a calibration run."
    ]
    assert precision.kwargs["reference"] == "Warm up for 30 minutes."
    assert precision.kwargs["user_input"] == "How long should the warm-up be?"
    assert recall.kwargs["retrieved_contexts"] == grounded.kwargs["retrieved_contexts"]


def test_no_passage_means_no_scores_at_all() -> None:
    no_search = {"transcript": {"turns": [{"answer": "Hello.", "tool_calls": []}]}}
    assert _evaluate(Fake(1.0), Fake(1.0), Fake(1.0), output=no_search) == []


def test_an_abstention_is_not_checked_for_groundedness_or_context() -> None:
    declined = {
        "transcript": {
            "turns": [
                {
                    "answer": "The documents do not cover that.",
                    "tool_calls": OUTPUT["transcript"]["turns"][0]["tool_calls"],
                }
            ]
        }
    }
    grounded = Fake(1.0)
    scores = _evaluate(grounded, Fake(1.0), Fake(1.0), output=declined)
    assert scores == []
    assert grounded.kwargs == {}


def test_context_scores_need_a_reference_answer() -> None:
    expected = {**EXPECTED, "reference": None}
    names = [s["name"] for s in _evaluate(Fake(1.0), Fake(1.0), Fake(1.0), expected=expected)]
    assert names == ["groundedness_passages_ragas"]


def test_a_failing_metric_gives_no_score_but_does_not_stop_the_others() -> None:
    scores = _evaluate(Fake(RuntimeError("gateway down")), Fake(1.0), Fake(1.0))
    assert [s["name"] for s in scores] == ["context_precision_ragas", "context_recall_ragas"]


def test_a_nan_result_gives_no_score() -> None:
    scores = _evaluate(Fake(float("nan")), Fake(1.0), Fake(1.0))
    assert "groundedness_passages_ragas" not in [s["name"] for s in scores]


def test_the_reasons_log_records_the_passages_and_the_failure(tmp_path) -> None:
    import json

    path = tmp_path / "reasons.jsonl"
    evaluate = rs.make_generation_ragas_item_evaluator(
        groundedness=Fake(RuntimeError("boom")),
        precision=Fake(1.0),
        recall=Fake(1.0),
        reasons_path=path,
    )
    evaluate(input=INPUT, output=OUTPUT, expected_output=EXPECTED, metadata={})
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    failed = next(r for r in records if r["judge"] == "groundedness_passages_ragas")
    assert failed["verdict"] is None
    assert failed["reason"] == "judge error: boom"
    assert failed["passages"] == rs.passage_contexts(
        [
            Passage(
                1,
                "zephyr_handbook.md",
                "Power the Zephyr T3 for 30 minutes before a calibration run.",
            )
        ]
    )


def test_the_item_evaluator_returns_the_deterministic_scores() -> None:
    evaluate = make_generation_item_evaluator()
    scores = evaluate(input=INPUT, output=OUTPUT, expected_output=EXPECTED, metadata={})
    names = {s["name"] for s in scores}
    assert {"citation_precision", "citation_recall", "tool_decision_correct"} <= names


def test_the_run_evaluator_means_each_score_over_the_items() -> None:
    def item(*evaluations):
        return SimpleNamespace(
            evaluations=[SimpleNamespace(name=n, value=v) for n, v in evaluations]
        )

    results = [
        item(("citation_precision", 1.0), ("tool_decision_correct", True)),
        item(("citation_precision", 0.5)),
    ]
    rows = make_generation_run_evaluator()(item_results=results)
    by_name = {row["name"]: row["value"] for row in rows}
    assert by_name == {"citation_precision": 0.75, "tool_decision_correct": 1.0}
