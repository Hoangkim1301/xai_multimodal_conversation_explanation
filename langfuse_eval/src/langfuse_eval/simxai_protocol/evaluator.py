"""Unified evaluator for the SimXAI evaluation protocol (live agent & offline logs).

Implements the three evaluation levels and three evaluation aspects from
https://github.com/bach-mr/SimXAI:
  - Levels: ``single-turn``, ``multi-turn``, ``dialogue``
  - Aspects:
      1. ``parsing`` (tool-selection accuracy against expected SimXAI tool labels)
      2. ``faithfulness`` (``preserved`` vs. ``not_preserved`` against tool outputs)
      3. ``contextualization`` (2-stage: ``context_relevance`` 0/1, then
         ``contextual_coherence`` JSON ``true``/``false`` gated on ``context_relevance == 1``)

Supports two modes:
  - **Live mode** (``evaluate_live``): streams each dialogue through the running
    SIMXAI LangGraph agent via ``RunnerClient``, collects per-turn tool calls,
    tool outputs, and assistant answers, then evaluates the requested aspects.
  - **Offline mode** (``evaluate_offline``): evaluates a recorded CSV/JSON file
    (such as ``human_label_context_faithfulness.csv`` or a previous live export),
    and computes judge-vs-human agreement whenever human labels are present.
"""

from __future__ import annotations

import csv
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from langfuse_eval.api_client import state_messages
from langfuse_eval.simxai_protocol.datasets import (
    OfflineTurnRecord,
    ProtocolDialogue,
    match_tool_selection,
    normalize_expected_tools,
)
from langfuse_eval.simxai_protocol.judges import SimXAIJudgeClient
from langfuse_eval.simxai_protocol.prompts import HistoryTurn
from langfuse_eval.transcript import build_transcript_from_state

logger = logging.getLogger(__name__)

AspectName = Literal["parsing", "faithfulness", "contextualization"]
ALL_ASPECTS: tuple[AspectName, ...] = ("parsing", "faithfulness", "contextualization")


@dataclass
class TurnEvalRow:
    """Per-turn evaluation record written to ``results.csv`` and ``summary.json``."""

    dialogue_id: str
    level: str
    category: str
    turn_index: int
    user_question: str
    agent_tools: list[str] = field(default_factory=list)
    tool_responses: str = ""
    agent_response: str = ""
    expected_tool_raw: str | None = None
    expected_tools: list[str] = field(default_factory=list)
    parsing_correct: bool | None = None
    faithfulness_label: str | None = None
    context_relevant: int | None = None
    contextual_coherent: bool | None = None
    coherence_explanation: str = ""
    human_faithfulness: str | None = None
    human_context_relevant: int | None = None
    human_context_coherent: int | None = None
    error: str | None = None


@dataclass
class ProtocolEvalReport:
    """Aggregated metrics and per-turn rows for one SimXAI protocol run."""

    mode: Literal["live", "offline"]
    aspects: tuple[AspectName, ...]
    rows: list[TurnEvalRow]
    summary: dict[str, Any]

    def write(self, out_dir: Path) -> tuple[Path, Path]:
        """Write ``summary.json`` and ``results.csv`` to ``out_dir``."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path = out_dir / "summary.json"
        csv_path = out_dir / "results.csv"

        summary_payload = {
            "mode": self.mode,
            "aspects": list(self.aspects),
            "summary": self.summary,
            "turns": [asdict(row) for row in self.rows],
        }
        summary_path.write_text(
            json.dumps(summary_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        fieldnames = [
            "dialogue_id",
            "level",
            "category",
            "turn_index",
            "user_question",
            "agent_tools",
            "expected_tool_raw",
            "expected_tools",
            "parsing_correct",
            "faithfulness_label",
            "context_relevant",
            "contextual_coherent",
            "coherence_explanation",
            "human_faithfulness",
            "human_context_relevant",
            "human_context_coherent",
            "error",
            "tool_responses",
            "agent_response",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.rows:
                raw = asdict(row)
                raw["agent_tools"] = ",".join(row.agent_tools)
                raw["expected_tools"] = ",".join(row.expected_tools)
                writer.writerow({k: raw.get(k, "") for k in fieldnames})

        return summary_path, csv_path


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def aggregate_metrics(rows: Sequence[TurnEvalRow]) -> dict[str, Any]:
    """Compute overall and per-level metrics for Parsing, Faithfulness, and Contextualization."""
    summary: dict[str, Any] = {"total_turns": len(rows)}

    # 1. Parsing / tool-selection accuracy
    parsing_rows = [r for r in rows if r.parsing_correct is not None]
    if parsing_rows:
        correct = sum(1 for r in parsing_rows if r.parsing_correct)
        by_tool: dict[str, dict[str, Any]] = {}
        for r in parsing_rows:
            key = r.expected_tool_raw or "unlabeled"
            bucket = by_tool.setdefault(key, {"correct": 0, "total": 0})
            bucket["total"] += 1
            if r.parsing_correct:
                bucket["correct"] += 1
        for bucket in by_tool.values():
            bucket["accuracy"] = _rate(bucket["correct"], bucket["total"])
        summary["parsing"] = {
            "correct": correct,
            "total": len(parsing_rows),
            "accuracy": _rate(correct, len(parsing_rows)),
            "by_expected_tool": by_tool,
        }

    # 2. Faithfulness (preserved rate + optional agreement with human labels)
    faith_rows = [r for r in rows if r.faithfulness_label in {"preserved", "not_preserved"}]
    faith_errors = sum(1 for r in rows if r.faithfulness_label == "error")
    if faith_rows or faith_errors:
        preserved = sum(1 for r in faith_rows if r.faithfulness_label == "preserved")
        faith_summary: dict[str, Any] = {
            "preserved": preserved,
            "not_preserved": len(faith_rows) - preserved,
            "errors": faith_errors,
            "total_scored": len(faith_rows),
            "preservation_rate": _rate(preserved, len(faith_rows)),
        }
        human_pairs = [
            (r.faithfulness_label, r.human_faithfulness)
            for r in faith_rows
            if r.human_faithfulness in {"preserved", "not_preserved"}
        ]
        if human_pairs:
            agree = sum(1 for pred, gold in human_pairs if pred == gold)
            faith_summary["human_agreement"] = {
                "matched": agree,
                "total": len(human_pairs),
                "accuracy": _rate(agree, len(human_pairs)),
            }
        summary["faithfulness"] = faith_summary

    # 3. Contextualization (Stage 1 context dependency + Stage 2 contextual coherence)
    ctx_rows = [r for r in rows if r.context_relevant in {0, 1}]
    coh_rows = [r for r in rows if r.contextual_coherent is not None]
    if ctx_rows or coh_rows:
        dep_count = sum(1 for r in ctx_rows if r.context_relevant == 1)
        coh_true = sum(1 for r in coh_rows if r.contextual_coherent is True)
        ctx_summary: dict[str, Any] = {
            "context_dependent_turns": dep_count,
            "total_classified": len(ctx_rows),
            "context_dependency_rate": _rate(dep_count, len(ctx_rows)),
            "coherent_turns": coh_true,
            "total_coherence_evaluated": len(coh_rows),
            "contextual_coherence_rate": _rate(coh_true, len(coh_rows)),
        }
        rel_pairs = [
            (r.context_relevant, r.human_context_relevant)
            for r in ctx_rows
            if r.human_context_relevant in {0, 1}
        ]
        if rel_pairs:
            rel_agree = sum(1 for pred, gold in rel_pairs if pred == gold)
            ctx_summary["context_relevance_human_agreement"] = {
                "matched": rel_agree,
                "total": len(rel_pairs),
                "accuracy": _rate(rel_agree, len(rel_pairs)),
            }
        coh_pairs = [
            (int(bool(r.contextual_coherent)), r.human_context_coherent)
            for r in coh_rows
            if r.human_context_coherent in {0, 1}
        ]
        if coh_pairs:
            coh_agree = sum(1 for pred, gold in coh_pairs if pred == gold)
            ctx_summary["contextual_coherence_human_agreement"] = {
                "matched": coh_agree,
                "total": len(coh_pairs),
                "accuracy": _rate(coh_agree, len(coh_pairs)),
            }
        summary["contextualization"] = ctx_summary

    # 4. Per-level breakdown if multiple levels are present
    levels = sorted({r.level for r in rows if r.level})
    if len(levels) > 1:
        summary["by_level"] = {
            lvl: aggregate_metrics([r for r in rows if r.level == lvl]) for lvl in levels
        }

    return summary


def _score_row_aspects(
    row: TurnEvalRow,
    *,
    history: Sequence[HistoryTurn],
    aspects: Iterable[AspectName],
    judge: SimXAIJudgeClient | None,
) -> None:
    aspect_set = set(aspects)

    # 1. Parsing / Tool-selection accuracy
    if "parsing" in aspect_set and row.expected_tools:
        row.parsing_correct = match_tool_selection(row.agent_tools, row.expected_tools)

    # 2. Faithfulness
    if "faithfulness" in aspect_set and judge is not None and row.tool_responses.strip():
        faith = judge.evaluate_faithfulness(
            user_question=row.user_question,
            tool_responses=row.tool_responses,
            agent_response=row.agent_response,
        )
        row.faithfulness_label = faith.label

    # 3. Contextualization (Stage 1 -> Stage 2 gated on context_relevant == 1)
    if "contextualization" in aspect_set and judge is not None:
        rel = judge.evaluate_context_relevance(user_question=row.user_question)
        row.context_relevant = rel.relevant
        if rel.relevant == 1 and history:
            coh = judge.evaluate_contextual_coherence(
                history=history,
                current_question=row.user_question,
                agent_response=row.agent_response,
            )
            row.contextual_coherent = coh.coherent
            row.coherence_explanation = coh.explanation


def evaluate_offline(
    records: Sequence[OfflineTurnRecord],
    *,
    aspects: Sequence[AspectName] = ALL_ASPECTS,
    judge: SimXAIJudgeClient | None = None,
    level: str = "dialogue",
) -> ProtocolEvalReport:
    """Evaluate recorded turns (CSV or JSON) across the requested SimXAI aspects."""
    if ({"faithfulness", "contextualization"} & set(aspects)) and judge is None:
        raise ValueError("Faithfulness and contextualization require a SimXAIJudgeClient")

    rows: list[TurnEvalRow] = []
    history_by_dialogue: dict[str, list[HistoryTurn]] = {}

    for rec in records:
        expected = (
            sorted(normalize_expected_tools(rec.expected_tool_raw))
            if rec.expected_tool_raw is not None
            else []
        )
        row = TurnEvalRow(
            dialogue_id=rec.dialogue_id,
            level=level,
            category="offline",
            turn_index=rec.turn_index,
            user_question=rec.user_question,
            agent_tools=list(rec.agent_tools),
            tool_responses=rec.tool_responses,
            agent_response=rec.agent_response,
            expected_tool_raw=rec.expected_tool_raw,
            expected_tools=expected,
            human_faithfulness=rec.human_faithfulness,
            human_context_relevant=rec.human_context_relevant,
            human_context_coherent=rec.human_context_coherent,
        )
        history = history_by_dialogue.setdefault(rec.dialogue_id, [])
        _score_row_aspects(row, history=history, aspects=aspects, judge=judge)
        history.append(HistoryTurn(rec.user_question, rec.agent_response))
        rows.append(row)

    return ProtocolEvalReport(
        mode="offline",
        aspects=tuple(aspects),
        rows=rows,
        summary=aggregate_metrics(rows),
    )


def _format_transcript_tool_responses(turn: Any) -> tuple[list[str], str]:
    """Extract ordered tool names and combined ``tool: result`` text from a TurnTranscript."""
    names: list[str] = []
    lines: list[str] = []
    for call in getattr(turn, "tool_calls", None) or []:
        name = str(getattr(call, "name", "") or "tool")
        if name and name not in names:
            names.append(name)
        result = getattr(call, "result", None)
        if result is not None:
            rendered = result if isinstance(result, str) else json.dumps(result, default=str)
            lines.append(f"{name}: {rendered}")
        else:
            err = getattr(call, "error", None) or getattr(call, "error_kind", None) or "failed"
            lines.append(f"{name}: FAILED ({err})")
    return names, "\n".join(lines)


async def evaluate_live(
    dialogues: Sequence[ProtocolDialogue],
    *,
    api: Any,
    aspects: Sequence[AspectName] = ALL_ASPECTS,
    judge: SimXAIJudgeClient | None = None,
) -> ProtocolEvalReport:
    """Run ``dialogues`` against the live SIMXAI agent via ``RunnerClient`` and score them."""
    if ({"faithfulness", "contextualization"} & set(aspects)) and judge is None:
        raise ValueError("Faithfulness and contextualization require a SimXAIJudgeClient")

    rows: list[TurnEvalRow] = []
    for dialogue in dialogues:
        thread_id: str | None = None
        recorded_turns: set[int] = set()
        try:
            thread_id = await api.create_thread()
            history: list[HistoryTurn] = []
            messages_before: list[Any] = []

            for proto_turn in dialogue.turns:
                async for _event in api.runs_stream(thread_id, proto_turn.user_message):
                    pass

                state = await api.get_state(thread_id)
                messages_after = state_messages(state)
                turn_transcript = build_transcript_from_state(
                    messages_before,
                    messages_after,
                    proto_turn.user_message,
                )
                messages_before = messages_after

                tr_turn = turn_transcript.turns[0] if turn_transcript.turns else None
                agent_tools, tool_resp = (
                    _format_transcript_tool_responses(tr_turn) if tr_turn is not None else ([], "")
                )
                agent_answer = str(getattr(tr_turn, "answer", "") or "") if tr_turn else ""

                row = TurnEvalRow(
                    dialogue_id=dialogue.item_id,
                    level=dialogue.level,
                    category=dialogue.category,
                    turn_index=proto_turn.turn_index,
                    user_question=proto_turn.user_message,
                    agent_tools=agent_tools,
                    tool_responses=tool_resp,
                    agent_response=agent_answer,
                    expected_tool_raw=proto_turn.expected_tool_raw,
                    expected_tools=sorted(proto_turn.expected_tools),
                )
                _score_row_aspects(row, history=history, aspects=aspects, judge=judge)
                history.append(HistoryTurn(proto_turn.user_message, agent_answer))
                rows.append(row)
                recorded_turns.add(proto_turn.turn_index)
        except Exception as exc:  # noqa: BLE001
            logger.warning("dialogue %s failed: %s", dialogue.item_id, exc)
            # Only turns that were not already scored get an error row, so a failure
            # midway does not duplicate the turns recorded before it.
            rows.extend(
                TurnEvalRow(
                    dialogue_id=dialogue.item_id,
                    level=dialogue.level,
                    category=dialogue.category,
                    turn_index=proto_turn.turn_index,
                    user_question=proto_turn.user_message,
                    expected_tool_raw=proto_turn.expected_tool_raw,
                    expected_tools=sorted(proto_turn.expected_tools),
                    error=str(exc),
                )
                for proto_turn in dialogue.turns
                if proto_turn.turn_index not in recorded_turns
            )
        finally:
            if thread_id is not None:
                try:
                    await api.delete_thread_instance(thread_id)
                except Exception:  # noqa: BLE001
                    logger.debug("cleanup instance failed for %s", thread_id)
                try:
                    await api.delete_thread(thread_id)
                except Exception:  # noqa: BLE001
                    logger.debug("cleanup thread failed for %s", thread_id)

    return ProtocolEvalReport(
        mode="live",
        aspects=tuple(aspects),
        rows=rows,
        summary=aggregate_metrics(rows),
    )
