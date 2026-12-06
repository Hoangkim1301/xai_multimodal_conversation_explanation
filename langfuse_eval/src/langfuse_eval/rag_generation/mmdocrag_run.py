"""Score the recorded MMDocRAG agent turns in Langfuse (issue #260, phase B).

One run = one Langfuse experiment on ``simxai/rag-generation-mmdocrag``:

1. a temporary evaluation rule is created for THIS dataset only (root observations, datasetId
   filter), carrying the two existing server-side judges ``Check Answer Groundedness`` and
   ``Answer Relevance``; the existing live rule on other datasets is not touched;
2. the experiment runs over the recorded agent turns (no agent call) with the deterministic and
   in-process RAGAS item scores; the server judges score each root observation as it arrives;
3. the run waits until every trace carries both server scores (or the timeout), then the rule is
   DISABLED again, in a ``finally`` so a failed run cannot leave it on;
4. the per-item scores (local + server) are written to a git-ignored JSONL that ``report`` reads.

Judges: the server judges use the project LLM connection ``simxai-judge``; the in-process RAGAS
judge uses ``JUDGE_INPROC_MODEL``. The launcher pins both to ``deepseek-v4.1-flash``.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx

from langfuse_eval.rag_generation.mmdocrag import (
    DATASET_NAME,
    EVALUATOR_NAMES,
    make_item_evaluator,
    make_task,
    numeric_score,
    rule_payload,
)
from langfuse_eval.rag_generation.mmdocrag_ragas import make_ragas_item_evaluator
from langfuse_eval.rag_retrieval.questions import Question

RULE_NAME = "#260 MMDocRAG generation (temporary, this dataset only; disabled after the run)"
WAIT_TIMEOUT_S = 40 * 60
POLL_S = 20.0
RUN_DESCRIPTION = (
    "MMDocRAG generation (issue #260, phase B): the real agent, RAG on, scope "
    "eval-mmdocrag-vlm-structure, hybrid, top_k 10, reranker none; recorded turns scored."
)


class LangfuseHttp:
    """Raw public-API calls for the evaluator and rule endpoints (the SDK has no wrapper)."""

    def __init__(self, base_url: str, public_key: str, secret_key: str) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            auth=(public_key, secret_key),
            timeout=60,
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LangfuseHttp:
        env = os.environ if environ is None else environ
        base = env.get("LANGFUSE_HOST") or env.get("LANGFUSE_BASE_URL") or ""
        public, secret = env.get("LANGFUSE_PUBLIC_KEY", ""), env.get("LANGFUSE_SECRET_KEY", "")
        if not (base and public and secret):
            raise RuntimeError(
                "LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are needed"
            )
        return cls(base, public, secret)

    def get(self, path: str) -> Any:
        response = self._client.get(path)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, body: Mapping[str, Any]) -> Any:
        response = self._client.post(path, json=dict(body))
        response.raise_for_status()
        return response.json()

    def patch(self, path: str, body: Mapping[str, Any]) -> Any:
        response = self._client.patch(path, json=dict(body))
        response.raise_for_status()
        return response.json()


def find_evaluator_ids(
    http: LangfuseHttp, names: Sequence[str] = EVALUATOR_NAMES
) -> dict[str, str]:
    """The ids of the named evaluators. A missing name is an error, never a silent skip."""
    data = http.get("/api/public/v2/evaluators").get("data") or []
    ids = {str(item["name"]): str(item["id"]) for item in data if item.get("name") in names}
    missing = [name for name in names if name not in ids]
    if missing:
        raise RuntimeError(f"Langfuse evaluators not found: {', '.join(missing)}")
    return ids


def create_rule(http: LangfuseHttp, payload: Mapping[str, Any]) -> str:
    created = http.post("/api/public/v2/evaluation-rules", payload)
    rule_id = created.get("id") or (created.get("data") or {}).get("id")
    if not rule_id:
        raise RuntimeError("Langfuse did not return an id for the evaluation rule")
    return str(rule_id)


def set_rule_enabled(http: LangfuseHttp, rule_id: str, enabled: bool) -> None:
    http.patch(f"/api/public/v2/evaluation-rules/{rule_id}", {"enabled": enabled})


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


def trace_scores(client: Any, trace_id: str) -> dict[str, float | None]:
    """The latest value of every score on one trace: a number, or None for an ``unknown`` verdict.

    A name with None is present (the judge ran), so the wait can finish; the row keeps no value.
    """
    values: dict[str, tuple[Any, Any]] = {}
    cursor: str | None = None
    while True:
        page = client.api.scores.get_many(trace_id=trace_id, limit=100, cursor=cursor)
        for score in page.data:
            existing = values.get(score.name)
            if existing is None or score.updated_at >= existing[1]:
                values[score.name] = (score.value, score.updated_at)
        cursor = page.meta.cursor if page.meta else None
        if not cursor:
            break
    return {name: numeric_score(value) for name, (value, _) in values.items()}


def wait_for_server_scores(
    client: Any,
    trace_ids: Sequence[str],
    *,
    names: Sequence[str] = EVALUATOR_NAMES,
    timeout_s: float = WAIT_TIMEOUT_S,
    poll_s: float = POLL_S,
    now: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, dict[str, float | None]]:
    """Poll until every trace carries every server score name (a value or an ``unknown``).

    Returns what exists per trace; a name with None is an ``unknown`` verdict, not a missing one.
    """
    deadline = now() + timeout_s
    found: dict[str, dict[str, float | None]] = {}
    while True:
        for trace_id in trace_ids:
            if not set(names) <= set(found.get(trace_id, {})):
                found[trace_id] = trace_scores(client, trace_id)
        complete = all(set(names) <= set(found.get(t, {})) for t in trace_ids)
        if complete or now() >= deadline:
            return found
        sleep(poll_s)


def item_row(
    result: Any,
    server: Mapping[str, float | None],
) -> dict[str, Any]:
    """One JSONL row: question, type, trace id, output costs and every score of the item.

    ``verdicts`` keeps the server judges as read (None = ``unknown``), so a judge that ran and
    answered unknown is not counted as one that did not run.
    """
    item = result.item
    metadata = (
        item.get("metadata") if isinstance(item, Mapping) else getattr(item, "metadata", {})
    ) or {}
    output = result.output if isinstance(result.output, Mapping) else {}
    scores = {e.name: numeric_score(e.value) for e in result.evaluations or []}
    scores = {name: value for name, value in scores.items() if value is not None}
    scores.update({name: value for name, value in server.items() if value is not None})
    return {
        "verdicts": {name: server[name] for name in EVALUATOR_NAMES if name in server},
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
        "scores": scores,
    }


def run_generation(
    *,
    client: Any,
    http: LangfuseHttp,
    questions: Sequence[Question],
    records: Mapping[str, Mapping[str, Any]],
    run_name: str,
    reasons_path: Path,
    out_path: Path,
    judge_model: str,
    dataset_name: str = DATASET_NAME,
    wait_timeout_s: float = WAIT_TIMEOUT_S,
    ragas_evaluator: Any = None,
) -> dict[str, Any]:
    """Run the experiment, wait for the server judges, disable the rule, write the item rows.

    Everything that can fail before Langfuse is written (records, dataset items, the RAGAS judge
    configuration, the evaluator ids) is checked first, so a bad setup creates no rule.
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
    dataset.items = [item for item in dataset.items if item.id in wanted]
    evaluator_ids = find_evaluator_ids(http)
    if ragas_evaluator is None:
        ragas_evaluator = make_ragas_item_evaluator(reasons_path=reasons_path)
    rule_id = create_rule(
        http,
        rule_payload(dataset.id, list(evaluator_ids.values()), name=RULE_NAME),
    )
    try:
        result = dataset.run_experiment(
            name=run_name,
            run_name=run_name,
            description=RUN_DESCRIPTION,
            task=make_task(records),
            evaluators=[make_item_evaluator(), ragas_evaluator],
            max_concurrency=1,
            metadata={
                "scope": "eval-mmdocrag-vlm-structure",
                "retriever": "hybrid",
                "reranker": "none",
                "top_k": "10",
                "judge": judge_model,
            },
        )
        client.flush()
        trace_ids = [item.trace_id for item in result.item_results if item.trace_id]
        server = wait_for_server_scores(client, trace_ids, timeout_s=wait_timeout_s)
    finally:
        set_rule_enabled(http, rule_id, False)
    rows = [item_row(item, server.get(item.trace_id, {})) for item in result.item_results]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    missing_server = sum(1 for row in rows if not set(EVALUATOR_NAMES) <= set(row["verdicts"]))
    return {
        "run": run_name,
        "items": len(rows),
        "rule_id": rule_id,
        "rule_disabled": True,
        "server_scores_missing_items": missing_server,
        "out": str(out_path),
    }
