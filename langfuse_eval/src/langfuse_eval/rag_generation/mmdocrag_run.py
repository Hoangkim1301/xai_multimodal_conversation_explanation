"""Score the recorded MMDocRAG agent turns (issue #260, phase B).

One run = one Langfuse experiment per batch on ``simxai/rag-generation-mmdocrag``, over the RECORDED
agent turns (no agent call):

* deterministic item scores (citations, tool decision, confusion, tokens, time);
* the Langfuse gallery templates run in-process on ``JUDGE_INPROC_MODEL``: correctness (Check
  Correctness), groundedness (Check Answer Groundedness) and relevance (Check Answer Relevance);
* optionally RAGAS goal accuracy (``include_goal``, off by default).

No evaluation rule is created and no server judge is waited for. Each batch appends its rows to the
git-ignored items JSONL, so a killed run resumes after its last finished batch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from langfuse_eval.rag_generation.mmdocrag import (
    DATASET_NAME,
    GALLERY_SCORE_NAMES,
    make_item_evaluator,
    make_task,
    numeric_score,
)
from langfuse_eval.rag_generation.mmdocrag_gallery import make_gallery_evaluator
from langfuse_eval.rag_generation.mmdocrag_ragas import make_ragas_item_evaluator
from langfuse_eval.rag_retrieval.questions import Question

RUN_DESCRIPTION = (
    "MMDocRAG generation (issue #260, phase B): the real agent, RAG on, scope "
    "eval-mmdocrag-vlm-structure, hybrid, top_k 10, reranker none; recorded turns scored."
)


def read_agent_log(path: Path) -> dict[str, dict[str, Any]]:
    """The recorded agent turns by question id. A repeated id keeps the last record."""
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            records[str(record["question_id"])] = record
    return records


def check_records(questions: Sequence[Question], records: Mapping[str, Any]) -> list[str]:
    """Question ids with no recorded turn. The run refuses to start while any is missing."""
    return [question.id for question in questions if question.id not in records]


def item_row(result: Any) -> dict[str, Any]:
    """One JSONL row: question, type, trace id, output costs, every score and every judge label."""
    item = result.item
    metadata = (
        item.get("metadata") if isinstance(item, Mapping) else getattr(item, "metadata", {})
    ) or {}
    output = result.output if isinstance(result.output, Mapping) else {}
    scores: dict[str, float] = {}
    labels: dict[str, str] = {}
    for evaluation in result.evaluations or []:
        value = numeric_score(evaluation.value)
        if value is not None:
            scores[evaluation.name] = value
        label = (evaluation.metadata or {}).get("label") if evaluation.metadata else None
        if label:
            labels[evaluation.name] = str(label)
    return {
        "question_id": str(metadata.get("question_id", "")),
        "type": str(metadata.get("type", "")),
        "trace_id": result.trace_id,
        "status": output.get("status"),
        "answer": output.get("answer", ""),
        "usage": output.get("usage", {}),
        "search_count": output.get("search_count", 0),
        "tool_result_chars": output.get("tool_result_chars", 0),
        "retrieval_seconds": output.get("retrieval_seconds", 0.0),
        "elapsed_seconds": output.get("elapsed_seconds", 0.0),
        "labels": labels,
        "scores": scores,
    }


def read_done_ids(out_path: Path) -> set[str]:
    """Question ids already written to the items file (empty if it does not exist yet)."""
    return {str(row.get("question_id", "")) for row in _read_rows(out_path)}


def _read_rows(out_path: Path) -> list[dict[str, Any]]:
    if not out_path.exists():
        return []
    return [
        json.loads(line)
        for line in out_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_generation(
    *,
    client: Any,
    questions: Sequence[Question],
    records: Mapping[str, Mapping[str, Any]],
    run_name: str,
    reasons_path: Path,
    out_path: Path,
    judge_model: str,
    base_url: str = "",
    api_key: str = "",
    dataset_name: str = DATASET_NAME,
    batch_size: int = 1,
    include_goal: bool = False,
    gallery_evaluator: Any = None,
    goal_evaluator: Any = None,
) -> dict[str, Any]:
    """Score the questions in batches; each batch is one experiment and one append.

    Questions already in ``out_path`` are skipped, so a killed run resumes after its last finished
    batch (same ``run_name`` and ``out_path``). Everything that can fail before Langfuse is written
    (records, dataset items, the judge configuration) is checked first.
    """
    missing = check_records(questions, records)
    if missing:
        raise RuntimeError(
            f"{len(missing)} question(s) have no recorded agent turn, e.g. {missing[:3]}"
        )
    dataset = client.get_dataset(dataset_name)
    wanted = {f"rag-generation-{q.id}" for q in questions}
    present = {item.id for item in dataset.items}
    if wanted - present:
        raise RuntimeError(
            f"dataset {dataset_name} lacks {len(wanted - present)} item(s); sync first"
        )
    all_items = [item for item in dataset.items if item.id in wanted]
    done = read_done_ids(out_path)
    pending = [q for q in questions if q.id not in done]
    if pending:
        if gallery_evaluator is None:
            gallery_evaluator = make_gallery_evaluator(
                model=judge_model,
                base_url=base_url,
                api_key=api_key,
                reasons_path=reasons_path,
            )
        if include_goal and goal_evaluator is None:
            goal_evaluator = make_ragas_item_evaluator(reasons_path=reasons_path)
    evaluators = [make_item_evaluator(), gallery_evaluator]
    if include_goal:
        evaluators.append(goal_evaluator)
    scored = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, batch_size)
    for start in range(0, len(pending), step):
        batch = pending[start : start + step]
        batch_ids = {f"rag-generation-{q.id}" for q in batch}
        dataset.items = [item for item in all_items if item.id in batch_ids]
        result = dataset.run_experiment(
            name=run_name,
            run_name=run_name,
            description=RUN_DESCRIPTION,
            task=make_task(records),
            evaluators=evaluators,
            max_concurrency=1,
            metadata={
                "scope": "eval-mmdocrag-vlm-structure",
                "retriever": "hybrid",
                "reranker": "none",
                "top_k": "10",
                "judge": judge_model,
                "judges": "langfuse-gallery-in-process",
                "goal_accuracy": "on" if include_goal else "off",
            },
        )
        client.flush()
        rows = [item_row(item) for item in result.item_results]
        # One append per batch: a killed run keeps every finished batch and resumes after it.
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        scored += len(rows)
    all_rows = _read_rows(out_path)
    missing_gallery = sum(
        1 for row in all_rows if not set(GALLERY_SCORE_NAMES) <= set(row["scores"])
    )
    return {
        "run": run_name,
        "scored_this_invocation": scored,
        "skipped_already_done": len(done & {q.id for q in questions}),
        "items": len(all_rows),
        "judge": judge_model,
        "goal_accuracy": include_goal,
        "gallery_scores_missing_items": missing_gallery,
        "out": str(out_path),
    }
