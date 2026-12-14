"""Langfuse side of the retrieval harness: sync the dataset, run one experiment per config.

The experiment task calls the retriever directly (no agent) through ``RetrievalServer``. Item
evaluators write Recall@k, MRR, nDCG@k, scope leak and latency as scores on each item trace; the
run evaluator writes the run means with bootstrap intervals, the per-type means and the ingest
statistics of the configuration's scope.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.rag_retrieval.backend import DEFAULT_BACKEND_DIR, RetrievalServer
from langfuse_eval.rag_retrieval.metrics import (
    GoldSpan,
    RetrievedChunk,
    mean_reciprocal_rank,
    ndcg_at_k,
    percentile,
    recall_at_k,
    scope_leak_fraction,
)
from langfuse_eval.rag_retrieval.questions import (
    DATASET_NAME,
    Question,
    dataset_item,
    item_id,
    load_questions,
)
from langfuse_eval.rag_retrieval.stats import bootstrap_interval

RETRIEVERS = ("dense", "tsvector", "bm25", "hybrid")
RERANKERS = ("none", "endpoint", "llm")
CUTOFFS = (1, 3, 5, 10)
BY_TYPE_METRICS = ("recall_at_5", "mrr")
TYPE_ORDER = ("factual", "table", "multi_section", "cross_document", "unanswerable")
DATASET_DESCRIPTION = "Retrieval questions with page and section gold spans (issue #254)."


@dataclass(frozen=True)
class RunConfig:
    """One retrieval configuration. ``scope`` is the eval scope the corpus was ingested under."""

    scope: str
    retriever: str = "dense"
    reranker: str = "none"
    top_k: int = 10

    def __post_init__(self) -> None:
        if self.retriever not in RETRIEVERS:
            raise ValueError(f"retriever must be one of {RETRIEVERS}, got {self.retriever!r}")
        if self.reranker not in RERANKERS:
            raise ValueError(f"reranker must be one of {RERANKERS}, got {self.reranker!r}")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")

    def label(self) -> str:
        return f"{self.retriever}-{self.reranker}-k{self.top_k}"

    def metadata(self) -> dict[str, str]:
        """Experiment metadata must be strings."""
        return {
            "scope": self.scope,
            "retriever": self.retriever,
            "reranker": self.reranker,
            "top_k": str(self.top_k),
        }


def run_name_for(config: RunConfig, stamp: str) -> str:
    """Experiment ids derive from the run name, so the timestamp keeps reruns apart."""
    return f"rag-retrieval__{config.scope}__{config.label()}__{stamp}"


def request_for(config: RunConfig, question: str) -> dict[str, Any]:
    return {
        "query": question,
        "scope": config.scope,
        "retriever": config.retriever,
        "reranker": config.reranker,
        "top_k": config.top_k,
    }


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def make_task(server: RetrievalServer, config: RunConfig):
    """The experiment task: retrieve for the item's question, return the chunks and timings."""

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        question = _field(item, "input")["question"]
        reply = server.retrieve(request_for(config, question))
        return {
            "top_k": config.top_k,
            "chunks": reply["chunks"],
            "mode": reply["mode"],
            "latency_ms": reply["latency_ms"],
            "allowed_scopes": reply["allowed_scopes"],
        }

    return task


def _gold_spans(expected_output: Any) -> list[GoldSpan]:
    gold = _field(expected_output, "gold") or []
    return [
        GoldSpan(
            document=g["document"],
            page_start=g.get("page_start"),
            page_end=g.get("page_end"),
            section_prefix=g.get("section_prefix"),
        )
        for g in gold
    ]


def _retrieved(chunks: Sequence[Mapping[str, Any]]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            source=c["source"],
            scope=c["scope"],
            section=c.get("section") or "",
            page_start=c.get("page_start"),
            page_end=c.get("page_end"),
        )
        for c in chunks
    ]


def item_scores(output: Mapping[str, Any], expected_output: Any) -> dict[str, float]:
    """Every per-item score of one retrieval. Unanswerable items get no IR metrics."""
    chunks = _retrieved(output["chunks"])
    gold = _gold_spans(expected_output)
    top_k = int(output["top_k"])
    scores: dict[str, float] = {}
    if gold:
        for k in CUTOFFS:
            if k <= top_k:
                scores[f"recall_at_{k}"] = recall_at_k(chunks, gold, k)
                scores[f"ndcg_at_{k}"] = ndcg_at_k(chunks, gold, k)
        scores["mrr"] = mean_reciprocal_rank(chunks, gold)
    leak = scope_leak_fraction(chunks, output["allowed_scopes"])
    if leak is not None:
        scores["scope_leak"] = leak
    scores["query_latency_ms"] = float(output["latency_ms"])
    return scores


def make_item_evaluator():
    def item_evaluator(*, output: Any, expected_output: Any, **_: Any) -> list[Evaluation]:
        return [
            Evaluation(name=name, value=value)
            for name, value in item_scores(output, expected_output).items()
        ]

    return item_evaluator


def _run_statistics(values: Sequence[float]) -> dict[str, float]:
    interval = bootstrap_interval(values)
    return {"mean": interval.mean, "ci_low": interval.low, "ci_high": interval.high}


def run_summary(item_results: Sequence[Any]) -> dict[str, dict[str, float]]:
    """Per metric: mean and bootstrap interval over items; latency also has p50 and p95."""
    values: dict[str, list[float]] = defaultdict(list)
    by_type: dict[tuple[str, str], list[float]] = defaultdict(list)
    for result in item_results:
        question_type = str((_field(_field(result, "item"), "metadata") or {}).get("type", ""))
        for evaluation in getattr(result, "evaluations", []) or []:
            values[evaluation.name].append(float(evaluation.value))
            if evaluation.name in BY_TYPE_METRICS:
                by_type[(evaluation.name, question_type)].append(float(evaluation.value))
    summary: dict[str, dict[str, float]] = {}
    for name, series in values.items():
        if name == "query_latency_ms":
            summary[name] = {
                "mean": sum(series) / len(series),
                "p50": percentile(series, 0.5),
                "p95": percentile(series, 0.95),
            }
        else:
            summary[name] = _run_statistics(series)
    for (name, question_type), series in by_type.items():
        if question_type:
            summary[f"{name}__{question_type}"] = {"mean": sum(series) / len(series)}
    return summary


def run_scores(summary: Mapping[str, Mapping[str, float]], manifest: Mapping[str, Any]) -> list:
    """Flatten the summary and the ingest statistics into run-level ``Evaluation`` objects."""
    evaluations: list[Evaluation] = []
    for name, stats in summary.items():
        for suffix, value in stats.items():
            key = name if suffix == "mean" else f"{name}_{suffix}"
            evaluations.append(Evaluation(name=key, value=float(value)))
    if manifest:
        dim = int(manifest.get("embed_dim", 0))
        rows = int(manifest.get("scope_rows", manifest.get("chunks", 0)))
        evaluations.extend(
            [
                Evaluation(name="ingest_seconds", value=float(manifest.get("seconds", 0.0))),
                Evaluation(name="ingest_vlm_calls", value=float(manifest.get("vlm_calls", 0))),
                Evaluation(name="index_chunks", value=float(rows)),
                Evaluation(
                    name="index_text_bytes", value=float(manifest.get("scope_text_bytes", 0))
                ),
                Evaluation(name="index_vector_bytes", value=float(rows * dim * 4)),
            ]
        )
    return evaluations


def make_run_evaluator(manifest: Mapping[str, Any] | None = None):
    def run_evaluator(*, item_results: Sequence[Any], **_: Any) -> list[Evaluation]:
        return run_scores(run_summary(item_results), manifest or {})

    return run_evaluator


def sync_dataset(
    client: Any, questions: Sequence[Question], *, dataset_name: str = DATASET_NAME
) -> int:
    """Create the dataset if missing and upsert one item per question. Returns the item count."""
    try:
        client.get_dataset(dataset_name)
    except Exception:  # noqa: BLE001 - SDK error types vary; absence means create
        client.create_dataset(name=dataset_name, description=DATASET_DESCRIPTION)
    for question in questions:
        item = dataset_item(question)
        client.create_dataset_item(
            dataset_name=dataset_name,
            id=item["id"],
            input=item["input"],
            expected_output=item["expected_output"],
            metadata=item["metadata"],
        )
    return len(questions)


def run_experiment(
    *,
    client: Any,
    config: RunConfig,
    questions_path: Path,
    stamp: str,
    manifest: Mapping[str, Any] | None = None,
    dataset_name: str = DATASET_NAME,
    backend_dir: Path = DEFAULT_BACKEND_DIR,
    python: str | None = None,
) -> Any:
    """Run one configuration over the questions of ``questions_path``. Returns the SDK result."""
    questions = load_questions(questions_path)
    wanted = {item_id(q.id) for q in questions}
    dataset = client.get_dataset(dataset_name)
    present = {item.id for item in dataset.items}
    if wanted - present:
        raise RuntimeError(
            f"dataset {dataset_name} lacks {len(wanted - present)} question(s) of "
            f"{questions_path.name}; run the sync command first"
        )
    dataset.items = [item for item in dataset.items if item.id in wanted]
    name = run_name_for(config, stamp)
    verified = sum(q.verified for q in questions)
    description = (
        f"Retrieval only, no agent: {config.label()} on {config.scope}; "
        f"{verified} of {len(questions)} questions verified (checked against the PDFs by an LLM at the user's request, not by a human)"
    )
    kwargs: dict[str, Any] = {"python": python} if python else {}
    with RetrievalServer(backend_dir=backend_dir, **kwargs) as server:
        result = dataset.run_experiment(
            name=name,
            run_name=name,
            description=description,
            task=make_task(server, config),
            evaluators=[make_item_evaluator()],
            run_evaluators=[make_run_evaluator(manifest)],
            max_concurrency=1,
            metadata=config.metadata(),
        )
    client.flush()
    return name, result
