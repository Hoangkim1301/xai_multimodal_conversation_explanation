"""Experiment scoring, run summaries, dataset sync and the Markdown report on hand-built inputs."""

import math
from types import SimpleNamespace

import pytest

from langfuse_eval.rag_retrieval.experiment import (
    RunConfig,
    item_scores,
    request_for,
    run_name_for,
    run_scores,
    run_summary,
    sync_dataset,
)
from langfuse_eval.rag_retrieval.questions import FIXTURE_QUESTIONS, load_questions
from langfuse_eval.rag_retrieval.report import markdown_report

GOLD = [
    {
        "document": "a.md",
        "page_start": 2,
        "page_end": 2,
        "section_prefix": "2 Calibration > 2.1 Warm-up",
    }
]
CHUNKS = [
    {"source": "a.md", "scope": "eval-x", "section": "1 Intro", "page_start": 1, "page_end": 1},
    {
        "source": "a.md",
        "scope": "eval-x",
        "section": "2 Calibration > 2.1 Warm-up",
        "page_start": 2,
        "page_end": 2,
    },
    {"source": "b.md", "scope": "decoy", "section": "", "page_start": 2, "page_end": 2},
]
OUTPUT = {
    "top_k": 5,
    "chunks": CHUNKS,
    "mode": "dense",
    "latency_ms": 12.5,
    "allowed_scopes": ["global", "eval-x"],
}


def test_a_config_must_name_known_retrievers_rerankers_and_a_positive_top_k():
    with pytest.raises(ValueError, match="retriever"):
        RunConfig(scope="eval-x", retriever="colbert")
    with pytest.raises(ValueError, match="reranker"):
        RunConfig(scope="eval-x", reranker="cohere")
    with pytest.raises(ValueError, match="top_k"):
        RunConfig(scope="eval-x", top_k=0)


def test_run_names_carry_the_scope_config_and_a_stamp_and_the_request_is_scoped():
    config = RunConfig(scope="eval-text-structure", retriever="hybrid", top_k=10)

    assert run_name_for(config, "20261205-120000") == (
        "rag-retrieval__eval-text-structure__hybrid-none-k10__20261205-120000"
    )
    assert request_for(config, "q?") == {
        "query": "q?",
        "scope": "eval-text-structure",
        "retriever": "hybrid",
        "reranker": "none",
        "top_k": 10,
    }
    assert config.metadata()["top_k"] == "10"


def test_item_scores_match_the_hand_computed_values_for_one_gold_span():
    scores = item_scores(OUTPUT, {"answerable": True, "gold": GOLD})

    # The first hit is at rank 2: MRR 1/2. Relevance by rank is [no, yes, no]: nDCG@3 is
    # (1/log2(3)) / 1 because one gold span needs one relevant chunk (ideal 1).
    assert scores["recall_at_1"] == 0.0
    assert scores["recall_at_3"] == 1.0
    assert scores["recall_at_5"] == 1.0
    assert "recall_at_10" not in scores  # top_k is 5
    assert scores["mrr"] == 0.5
    assert scores["ndcg_at_1"] == 0.0
    assert scores["ndcg_at_3"] == pytest.approx(1 / math.log2(3))
    assert scores["scope_leak"] == pytest.approx(1 / 3)
    assert scores["query_latency_ms"] == 12.5


def test_an_unanswerable_item_gets_no_ir_metrics_but_still_gets_leak_and_latency():
    scores = item_scores(OUTPUT, {"answerable": False, "gold": []})

    assert set(scores) == {"scope_leak", "query_latency_ms"}


def test_run_summary_gives_means_intervals_latency_percentiles_and_type_means():
    def result(question_type, recall, latency):
        return SimpleNamespace(
            item=SimpleNamespace(metadata={"type": question_type}),
            evaluations=[
                SimpleNamespace(name="recall_at_5", value=recall),
                SimpleNamespace(name="query_latency_ms", value=latency),
            ],
        )

    summary = run_summary(
        [result("factual", 1.0, 10.0), result("table", 0.0, 20.0), result("factual", 1.0, 30.0)]
    )

    assert summary["recall_at_5"]["mean"] == pytest.approx(2 / 3)
    assert summary["recall_at_5"]["ci_low"] <= summary["recall_at_5"]["mean"]
    assert summary["recall_at_5__factual"] == {"mean": 1.0}
    assert summary["recall_at_5__table"] == {"mean": 0.0}
    assert summary["query_latency_ms"]["p50"] == pytest.approx(20.0)


def test_run_scores_include_ingest_and_index_statistics_from_the_manifest():
    manifest = {"embed_dim": 1024, "scope_rows": 7, "scope_text_bytes": 900, "seconds": 2.5}

    names = {e.name: e.value for e in run_scores({"recall_at_5": {"mean": 1.0}}, manifest)}

    assert names["recall_at_5"] == 1.0
    assert names["ingest_seconds"] == 2.5
    assert names["index_chunks"] == 7
    assert names["index_vector_bytes"] == 7 * 1024 * 4
    assert names["index_text_bytes"] == 900


class FakeClient:
    def __init__(self, existing=None):
        self.existing = existing
        self.created = []
        self.items = []

    def get_dataset(self, name):
        if self.existing is None:
            raise LookupError(name)
        return self.existing

    def create_dataset(self, *, name, description=None, **_):
        self.created.append(name)

    def create_dataset_item(self, *, dataset_name, id, input, expected_output, metadata):
        self.items.append((dataset_name, id, input, expected_output, metadata))


def test_sync_creates_the_dataset_once_and_upserts_one_item_per_question():
    client = FakeClient()
    questions = load_questions(FIXTURE_QUESTIONS)

    count = sync_dataset(client, questions)

    assert count == 6
    assert client.created == ["simxai/rag-retrieval"]
    dataset_name, item_id, input_, expected, metadata = client.items[0]
    assert dataset_name == "simxai/rag-retrieval"
    assert item_id == "rag-retrieval-warmup-duration"
    assert expected["gold"][0]["document"] == "zephyr_handbook.md"
    assert metadata["type"] == "factual"


def test_sync_does_not_create_an_existing_dataset():
    client = FakeClient(existing=object())

    sync_dataset(client, load_questions(FIXTURE_QUESTIONS))

    assert client.created == []


def test_markdown_report_renders_both_runs_and_a_paired_comparison():
    types = {"q0": "factual", "q1": "table"}
    first = {
        "q0": {"recall_at_5": 0.0, "mrr": 0.0, "scope_leak": 0.0, "query_latency_ms": 10.0},
        "q1": {"recall_at_5": 0.0, "mrr": 0.0, "scope_leak": 0.0, "query_latency_ms": 12.0},
    }
    second = {
        "q0": {"recall_at_5": 1.0, "mrr": 1.0, "scope_leak": 0.0, "query_latency_ms": 11.0},
        "q1": {"recall_at_5": 1.0, "mrr": 0.5, "scope_leak": 0.0, "query_latency_ms": 13.0},
    }

    text = markdown_report({"dense": first, "hybrid": second}, types=types)

    assert "| recall_at_5 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |" in text
    assert "### Paired comparison: hybrid minus dense" in text
    # Two equal differences: 2 of the 4 sign patterns reach |mean| = 1, so p = 0.5.
    assert "| recall_at_5 | +1.000 [+1.000, +1.000] | 0.5000 | 2 |" in text


def test_restrict_to_keeps_only_the_subset_and_the_report_names_it():
    from langfuse_eval.rag_retrieval.report import restrict_to

    runs = {
        "dense": {"q-1": {"recall_at_5": 1.0}, "q-2": {"recall_at_5": 0.0}},
        "hybrid": {"q-1": {"recall_at_5": 1.0}, "q-2": {"recall_at_5": 1.0}},
    }
    subset = restrict_to(runs, {"q-2"})

    assert subset == {
        "dense": {"q-2": {"recall_at_5": 0.0}},
        "hybrid": {"q-2": {"recall_at_5": 1.0}},
    }
    text = markdown_report(
        subset, types={"q-2": "factual"}, subset="Subset: the 1 verified questions only."
    )
    assert text.index("Subset: the 1 verified") < text.index("| Metric |")


def test_the_rag_retrieval_commands_parse_their_arguments_and_refuse_unknown_retrievers():
    from langfuse_eval.cli import build_parser

    args = build_parser().parse_args(
        [
            "rag-retrieval",
            "run",
            "--scope",
            "eval-text-structure",
            "--retriever",
            "hybrid",
            "--top-k",
            "5",
        ]
    )

    assert args.rag_command == "run"
    assert (args.retriever, args.reranker, args.top_k) == ("hybrid", "none", 5)
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["rag-retrieval", "run", "--scope", "x", "--retriever", "colbert"]
        )
