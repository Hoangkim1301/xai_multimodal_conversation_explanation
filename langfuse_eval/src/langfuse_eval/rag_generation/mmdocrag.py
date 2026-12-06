"""MMDocRAG generation scoring (issue #260, phase B): dataset items, transcripts, and item scores.

The agent answers are recorded beforehand by ``rag-retrieval agent-run`` (the real agent, RAG on,
scope ``eval-mmdocrag-vlm-structure``). This module turns each record into the SIMXAI transcript
shape (one turn: the question, the answer, one ``search_documents`` call per search whose result
is the text the model read), so the existing deterministic scores and the Langfuse Check Answer
Groundedness / Check Answer Relevance evaluators (which map ``$.transcript.turns[*]``) read it
unchanged. The experiment task only returns these outputs; it never calls the agent.

Items live in ``simxai/rag-generation-mmdocrag`` (ids ``rag-generation-mmdoc-NNNN``). The expected
output carries the benchmark's gold answer as ``reference``, for the correctness and noise metrics.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from langfuse import Evaluation

from langfuse_eval.rag_generation.metrics import SEARCH_TOOL, generation_scores
from langfuse_eval.rag_retrieval.metrics import percentile
from langfuse_eval.rag_retrieval.questions import Question
from langfuse_eval.rag_retrieval.stats import bootstrap_interval

DATASET_NAME = "simxai/rag-generation-mmdocrag"
DATASET_DESCRIPTION = (
    "MMDocRAG questions with the benchmark's gold answer as reference; document generation "
    "scores for the agent (issue #260, phase B)."
)
ITEM_ID_PREFIX = "rag-generation-"
CHARS_PER_TOKEN = 4
"""Estimate for the tool-result token count: the provider reports only the prompt total."""
JUDGE_LABEL = "LLM-judged, not human-checked"


def item_id(question_id: str) -> str:
    return ITEM_ID_PREFIX + question_id


def stratified_ids(questions: Sequence[Question], per_type: int, *, seed: int) -> list[str]:
    """Seeded pick of ``per_type`` question ids for each question type, in question-file order.

    A type with fewer questions than ``per_type`` contributes all of them. The same seed and
    question file always give the same ids (``random.Random(seed)``, one draw per type).
    """
    rng = random.Random(seed)  # noqa: S311 - seeded subset choice, not a security use
    chosen: set[str] = set()
    for qtype in sorted({q.type for q in questions}):
        ids = [q.id for q in questions if q.type == qtype]
        chosen.update(ids if len(ids) <= per_type else rng.sample(ids, per_type))
    return [q.id for q in questions if q.id in chosen]


def expected_output(question: Question) -> dict[str, Any]:
    return {
        "expected_source": "document",
        "answerable": True,
        "gold_documents": sorted({gold.document for gold in question.gold}),
        "reference": question.reference or "",
    }


def dataset_item(question: Question) -> dict[str, Any]:
    return {
        "id": item_id(question.id),
        "input": {"turns": [{"text": question.question, "attachments": []}]},
        "expected_output": expected_output(question),
        "metadata": {
            "suite": "rag-generation-mmdocrag",
            "question_id": question.id,
            "type": question.type,
        },
    }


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


def transcript_output(record: Mapping[str, Any]) -> dict[str, Any]:
    """The experiment output of one question: the SIMXAI transcript shape plus the run's costs."""
    searches = list(record.get("searches") or [])
    answer = str(record.get("answer") or "")
    calls = [
        {
            "name": SEARCH_TOOL,
            "args": {"query": search.get("query", "")},
            "result": str(search.get("result_text") or ""),
            "error_kind": None,
        }
        for search in searches
    ]
    return {
        "transcript": {
            "turns": [
                {"user": str(record.get("question") or ""), "answer": answer, "tool_calls": calls}
            ]
        },
        "answer": answer,
        "status": record.get("status"),
        "usage": dict(record.get("usage") or {}),
        "search_count": len(searches),
        "tool_result_chars": sum(len(call["result"]) for call in calls),
        "retrieval_seconds": float(record.get("retrieval_s") or 0.0),
        "elapsed_seconds": float(record.get("elapsed_s") or 0.0),
    }


def efficiency_scores(output: Mapping[str, Any]) -> dict[str, float]:
    """Deterministic cost of one turn. Token counts are omitted when the provider reports none."""
    usage = output.get("usage") or {}
    scores: dict[str, float] = {}
    if usage.get("input_tokens") is not None:
        scores["tokens_input"] = float(usage["input_tokens"])
    if usage.get("output_tokens") is not None:
        scores["tokens_output"] = float(usage["output_tokens"])
    scores["llm_calls"] = float(usage.get("llm_calls") or 0)
    scores["tokens_tool_result_est"] = float(output.get("tool_result_chars") or 0) / CHARS_PER_TOKEN
    scores["search_count"] = float(output.get("search_count") or 0)
    retrieval = float(output.get("retrieval_seconds") or 0.0)
    elapsed = float(output.get("elapsed_seconds") or 0.0)
    scores["retrieval_seconds"] = retrieval
    scores["generation_seconds"] = max(elapsed - retrieval, 0.0)
    scores["end_to_end_seconds"] = elapsed
    return scores


def make_task(records: Mapping[str, Mapping[str, Any]]):
    """The experiment task: the recorded agent turn of the item's question (no agent call)."""

    def task(*, item: Any, **_: Any) -> dict[str, Any]:
        metadata = _field(item, "metadata") or {}
        question_id = str(metadata.get("question_id", ""))
        record = records.get(question_id)
        if record is None:
            raise RuntimeError(f"no recorded agent turn for question {question_id}")
        return transcript_output(record)

    return task


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _as_evaluation(name: str, value: Any, comment: str) -> Evaluation:
    numeric = float(value) if isinstance(value, bool) else value
    return Evaluation(name=name, value=numeric, comment=comment[:500])


def make_item_evaluator():
    """Deterministic item scores: citation, tool decision, confusion and the turn's costs."""

    def evaluate(*, output: Any, expected_output: Any, **_: Any) -> list[Evaluation]:
        evaluations = [
            _as_evaluation(score["name"], score["value"], score.get("comment", ""))
            for score in generation_scores(output, expected_output)
        ]
        evaluations.extend(
            Evaluation(name=name, value=value) for name, value in efficiency_scores(output).items()
        )
        return evaluations

    return evaluate


EVALUATOR_NAMES = ("Check Answer Groundedness", "Answer Relevance")
"""The existing Langfuse-native LLM judges (judges/README.md) that the run reuses, unchanged."""


def rule_payload(
    dataset_id: str, evaluator_ids: Sequence[str], *, name: str, enabled: bool = True
) -> dict[str, Any]:
    """An evaluation rule that runs the given evaluators on the root observations of ONE dataset."""
    return {
        "name": name,
        "enabled": enabled,
        "sampling": 1,
        "filter": [
            {"type": "boolean", "column": "isRootObservation", "operator": "=", "value": True},
            {
                "type": "stringOptions",
                "column": "datasetId",
                "operator": "any of",
                "value": [dataset_id],
            },
        ],
        "evaluatorAssignments": [{"evaluatorId": evaluator_id} for evaluator_id in evaluator_ids],
    }


def numeric_score(value: Any) -> float | None:
    """A score value as a number. Categorical verdicts map true/false; ``unknown`` is no score."""
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "false"):
            return 1.0 if lowered == "true" else 0.0
        try:
            return float(lowered)
        except ValueError:
            return None
    return None


def _stats(values: Sequence[float]) -> tuple[float, float, float] | None:
    if not values:
        return None
    interval = bootstrap_interval(values)
    return interval.mean, interval.low, interval.high


def _cell(values: Sequence[float], *, percent: bool) -> str:
    stats = _stats(values)
    if stats is None:
        return "n/a"
    mean, low, high = stats
    scale = 100 if percent else 1
    fmt = "{:.1f}%" if percent else "{:.2f}"
    return (
        f"{fmt.format(mean * scale)} [{fmt.format(low * scale)}, {fmt.format(high * scale)}]"
        f" (n={len(values)})"
    )


# (label, score name in items, percent?) — the LLM-judged rows are labelled as such.
RUN_ROWS: tuple[tuple[str, str, bool, str], ...] = (
    ("Correctness, RAGAS AnswerCorrectness (fallback)", "correctness_ragas_fallback", False, "LLM"),
    ("Faithfulness (Langfuse Check Answer Groundedness)", "Check Answer Groundedness", True, "LLM"),
    ("Answer relevance (Langfuse Check Answer Relevance)", "Answer Relevance", True, "LLM"),
    ("Goal accuracy (RAGAS AgentGoalAccuracyWithoutReference)", "goal_accuracy_ragas", True, "LLM"),
    (
        "Noise sensitivity (RAGAS NoiseSensitivity, lower is better)",
        "noise_sensitivity_ragas",
        False,
        "LLM",
    ),
    ("Citation precision", "citation_precision", True, "deterministic"),
    ("Citation gold precision", "citation_gold_precision", True, "deterministic"),
    ("Citation recall", "citation_recall", True, "deterministic"),
    ("Citation name recall", "citation_name_recall", True, "deterministic"),
    ("Tool decision correct", "tool_decision_correct", True, "deterministic"),
    (
        "Document/model distinction (no confusion)",
        "document_model_distinction",
        True,
        "deterministic",
    ),
    ("False abstention (answerable items)", "false_abstention", True, "deterministic"),
    ("Abstention accuracy (unanswerable items)", "abstention_accuracy", True, "deterministic"),
)
COST_ROWS: tuple[tuple[str, str], ...] = (
    ("Input tokens (provider-reported, per turn)", "tokens_input"),
    ("Output tokens (provider-reported, per turn)", "tokens_output"),
    ("Tool-result tokens (estimate, chars/4, per turn)", "tokens_tool_result_est"),
    ("LLM calls per turn", "llm_calls"),
    ("Searches per turn", "search_count"),
    ("Retrieval seconds", "retrieval_seconds"),
    ("Generation seconds (end-to-end minus retrieval)", "generation_seconds"),
    ("End-to-end seconds", "end_to_end_seconds"),
)
TYPES = ("table", "multi_section", "factual")


def _cost_values(items: Sequence[Mapping[str, Any]], name: str) -> list[float]:
    if name == "tokens_input":
        return [float(i["usage"]["input_tokens"]) for i in items if _has_usage(i, "input_tokens")]
    if name == "tokens_output":
        return [float(i["usage"]["output_tokens"]) for i in items if _has_usage(i, "output_tokens")]
    if name == "tokens_tool_result_est":
        return [float(i.get("tool_result_chars") or 0) / CHARS_PER_TOKEN for i in items]
    if name == "llm_calls":
        return [float((i.get("usage") or {}).get("llm_calls") or 0) for i in items]
    if name == "search_count":
        return [float(i.get("search_count") or 0) for i in items]
    if name == "retrieval_seconds":
        return [float(i.get("retrieval_seconds") or 0.0) for i in items]
    if name == "generation_seconds":
        return [
            max(
                float(i.get("elapsed_seconds") or 0.0) - float(i.get("retrieval_seconds") or 0.0),
                0.0,
            )
            for i in items
        ]
    return [float(i.get("elapsed_seconds") or 0.0) for i in items]


def _has_usage(item: Mapping[str, Any], key: str) -> bool:
    return (item.get("usage") or {}).get(key) is not None


def render_report(
    items: Sequence[Mapping[str, Any]],
    *,
    judge_model: str,
    agent_model: str = "",
    total_questions: int | None = None,
    subset_seed: int | None = None,
    template_judges: bool = False,
) -> str:
    """Markdown: per metric the mean with a 95% bootstrap interval, overall and per question type,
    then tokens and seconds per turn (mean, p50, p95). Judged rows carry the judge's name."""
    if not items:
        return "# MMDocRAG generation results\n\nThere are no items in this run.\n"
    total = total_questions if total_questions is not None else len(items)
    if len(items) < total:
        per_type = ", ".join(f"{sum(1 for i in items if i.get('type') == t)} {t}" for t in TYPES)
        scope = (
            f"Subset: {len(items)} of {total} questions, stratified by type ({per_type}"
            + (f"; seed {subset_seed}" if subset_seed is not None else "")
            + ")."
        )
    else:
        scope = f"Questions: {len(items)} of {total}."
    lines = [
        "# MMDocRAG generation results (issue #260, phase B)",
        "",
        f"Judge model: `{judge_model}` for every LLM-judged row. LLM-judged, not human-checked; "
        "no judge calibration was run. Verdicts `unknown` are excluded, never counted as a pass."
        + (TEMPLATE_NOTE if template_judges else ""),
        "",
        "Setup: the real agent (`" + (agent_model or "AGENT_MODEL") + "`), RAG on, scope "
        "`eval-mmdocrag-vlm-structure` (VLM parse, structure chunker, 6 documents), hybrid "
        "retriever, top_k 10, reranker `none`. Gold answer: the MMDocRAG short answer. " + scope,
        "",
        "Cells are mean [95% bootstrap interval] (n = items that carry the score).",
        "",
        "## Quality and citation metrics",
        "",
        "| Metric | Judge | All | table | multi_section | factual |",
        "|---|---|---|---|---|---|",
    ]
    for label, name, percent, kind in RUN_ROWS:
        cells = [_cell(_scores_of(items, name, type_), percent=percent) for type_ in (None, *TYPES)]
        judge = f"`{judge_model}`" if kind == "LLM" else "none"
        if template_judges and name in TEMPLATE_ROW_LABELS:
            label = TEMPLATE_ROW_LABELS[name]
            judge = f"`{judge_model}` (in-process, template text)"
        lines.append(f"| {label} | {judge} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Tokens and time per turn",
        "",
        "| Metric | Mean | p50 | p95 | n |",
        "|---|---|---|---|---|",
    ]
    for label, name in COST_ROWS:
        values = _cost_values(items, name)
        if not values:
            lines.append(f"| {label} | n/a | n/a | n/a | 0 |")
            continue
        mean = sum(values) / len(values)
        lines.append(
            f"| {label} | {mean:.2f} | {percentile(values, 0.5):.2f} | "
            f"{percentile(values, 0.95):.2f} | {len(values)} |"
        )
    lines += [
        "",
        "Token counts are the provider's prompt and completion totals for the turn (all model "
        "calls). Tool-result tokens are an estimate (characters / 4), not a tokenizer count.",
        "",
    ]
    return "\n".join(lines)


TEMPLATE_ROW_LABELS: dict[str, str] = {
    "Check Answer Groundedness": (
        "Faithfulness (Check Answer Groundedness template text, run in-process)"
    ),
    "Answer Relevance": "Answer relevance (Answer Relevance template text, run in-process)",
}
TEMPLATE_NOTE = (
    " Faithfulness and answer relevance use the Langfuse template text, run in-process by this "
    "judge: the server evaluators are bound to `deepseek-v4.1-flash` and cannot be switched "
    "without changing a shared evaluator."
)
COMPARE_THRESHOLD = 0.1


def render_comparison(
    flash: Sequence[Mapping[str, Any]],
    pro: Sequence[Mapping[str, Any]],
    *,
    flash_label: str,
    pro_label: str,
) -> str:
    """Side-by-side of two judges on the questions both scored, for the judged rows only.

    A difference counts when the verdicts differ (for 0/1 scores) or when the values differ by more
    than ``COMPARE_THRESHOLD`` (for continuous scores). ``unknown`` and ``error`` are no score.
    """
    flash_by_id = {str(item.get("question_id")): item for item in flash}
    pro_by_id = {str(item.get("question_id")): item for item in pro}
    shared = sorted(set(flash_by_id) & set(pro_by_id))
    lines = [
        "## Side by side: the two judges on the same questions",
        "",
        f"{len(shared)} questions scored by both judges (`{flash_label}` vs `{pro_label}`). "
        "Difference = pro minus flash. Differing = verdicts differ (0/1 scores) or values differ "
        f"by more than {COMPARE_THRESHOLD} (continuous scores). Both are LLM-judged, not "
        "human-checked.",
        "",
        "| Metric | n | Flash mean | Pro mean | Mean difference | Differing |",
        "|---|---|---|---|---|---|",
    ]
    for label, name, _percent, kind in RUN_ROWS:
        if kind != "LLM":
            continue
        pairs = []
        for qid in shared:
            a = (flash_by_id[qid].get("scores") or {}).get(name)
            b = (pro_by_id[qid].get("scores") or {}).get(name)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                pairs.append((float(a), float(b)))
        if not pairs:
            lines.append(f"| {label} | 0 | n/a | n/a | n/a | n/a |")
            continue
        binary = all(v in (0.0, 1.0) for pair in pairs for v in pair)
        differing = sum(
            1 for a, b in pairs if (a != b if binary else abs(a - b) > COMPARE_THRESHOLD)
        )
        flash_mean = sum(a for a, _ in pairs) / len(pairs)
        pro_mean = sum(b for _, b in pairs) / len(pairs)
        lines.append(
            f"| {label} | {len(pairs)} | {flash_mean:.3f} | {pro_mean:.3f} | "
            f"{pro_mean - flash_mean:+.3f} | {differing} of {len(pairs)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _scores_of(
    items: Sequence[Mapping[str, Any]], name: str, question_type: str | None
) -> list[float]:
    values = []
    for item in items:
        if question_type is not None and item.get("type") != question_type:
            continue
        value = (item.get("scores") or {}).get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values
