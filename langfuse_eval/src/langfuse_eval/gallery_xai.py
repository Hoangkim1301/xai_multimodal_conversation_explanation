"""The Langfuse gallery groundedness judge for XAI scenarios, scored per turn.

Same template, labels and score as ``gallery_judges`` (the document-RAG run); only the inputs
differ, because an XAI scenario has several turns:

* ``groundedness_langfuse``: skipped for ``clarify`` turns (nothing to ground). Otherwise the
  context is this turn's tool results, then the earlier tool results (prefilled history and
  earlier live turns), then, when this turn called no tool, the tool descriptions and the model
  catalog. Skipped when that context is empty.

The scenario score is the mean over the scored turns. Scenarios with more than one turn also get
``groundedness_langfuse_turn_<n>`` per turn. It is a report signal, not in ``report.HARD_SCORES``
until a human spot-check passes (40 verdicts, 85% agreement).

Correctness and relevance are not scored on XAI scenarios (removed 2026-12-08, see
``judges/README.md``): the tool result is the reference, and completeness (``completeness``) covers
whether every ask was answered. Both gallery judges stay in ``gallery_judges`` for the MMDocRAG run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.gallery_judges import (
    GALLERY_LABEL,
    GROUNDEDNESS_SCORE,
    JUDGES,
    GalleryJudge,
    judge_label,
)
from langfuse_eval.judge_inprocess import (
    _append_reason,
    _as_mapping,
    _input_fingerprint,
    call_judge,
    extract_fields,
    render_tool_descriptions,
)
from langfuse_eval.self_correction import prefilled_tool_result_lines

NO_TOOL_RESULTS = "(no tool results)"
GROUNDEDNESS_JUDGES = tuple(spec for spec in JUDGES if spec.score_name == GROUNDEDNESS_SCORE)
CLARIFY = "clarify"
TOOL_CALL = "tool_call"
ANSWER = "answer"


def turn_actions(expected_output: Any) -> dict[int, str]:
    """Turn index -> the expected ``action`` (tool_call, answer or clarify)."""
    response = _as_mapping(_as_mapping(expected_output).get("response"))
    actions: dict[int, str] = {}
    for entry in response.get("turn_expectations") or []:
        entry_map = _as_mapping(entry)
        index = entry_map.get("turn_index")
        if isinstance(index, int) and entry_map.get("action"):
            actions[index] = str(entry_map["action"])
    return actions


def _turn_results(input_mapping: Any, turn: Any) -> list[str]:
    """Tool-result lines of one transcript turn (arguments and result, or the failure)."""
    _, _, context = extract_fields(input_mapping, {"transcript": {"turns": [turn]}})
    return [] if context == NO_TOOL_RESULTS else context.split("\n")


def groundedness_context(
    input_mapping: Any,
    turns: Sequence[Any],
    index: int,
    *,
    tool_descriptions: str = "",
    model_catalog: str = "",
) -> str:
    """Evidence for turn ``index`` as one block; ``""`` when there is none."""
    this_turn = _turn_results(input_mapping, turns[index])
    history = prefilled_tool_result_lines(_as_mapping(input_mapping).get("prefill") or [])
    for earlier in turns[:index]:
        history.extend(_turn_results(input_mapping, earlier))
    parts: list[str] = []
    if this_turn:
        parts.append("Tool results of this turn:\n" + "\n".join(this_turn))
    if history:
        parts.append("Tool results from the earlier conversation:\n" + "\n".join(history))
    if not this_turn:
        if tool_descriptions:
            parts.append("Tool descriptions (what the agent can do):\n" + tool_descriptions)
        if model_catalog:
            parts.append("Registered models:\n" + model_catalog)
    return "\n\n".join(parts) if (this_turn or history) else ""


def aggregate(values: Sequence[float]) -> float:
    """Scenario score from per-turn scores: the mean."""
    return sum(values) / len(values)


def make_xai_gallery_evaluator(
    *,
    model: str,
    base_url: str,
    api_key: str,
    judges: tuple[GalleryJudge, ...] = GROUNDEDNESS_JUDGES,
    tool_descriptions: Mapping[str, str] | None = None,
    model_catalog: str = "",
    reasons_path: Path | None = None,
    judge: Callable[..., str] = call_judge,
) -> Callable[..., list[Evaluation]]:
    """Item evaluator for XAI scenarios: the groundedness judge, per turn, then aggregated."""
    if not model:
        raise RuntimeError("the gallery judge needs JUDGE_INPROC_MODEL")
    specs = {spec.score_name: spec for spec in judges}
    descriptions = render_tool_descriptions(list(tool_descriptions or {}), tool_descriptions or {})

    def evaluate(
        *, input: Any, output: Any, expected_output: Any = None, **_: Any
    ) -> list[Evaluation]:
        case_input = _as_mapping(input)
        input_turns = [_as_mapping(t) for t in case_input.get("turns") or []]
        transcript = _as_mapping(_as_mapping(output).get("transcript"))
        turns = transcript.get("turns") or []
        actions = turn_actions(expected_output)
        fingerprint = _input_fingerprint(input)
        per_turn: dict[str, list[tuple[int, float, str]]] = {name: [] for name in specs}

        def record(
            name: str,
            index: int,
            label: str | None,
            value: float | None,
            reason: str,
            question: str,
        ) -> None:
            if value is not None and label is not None:
                per_turn[name].append((index, value, f"{label}; {reason}"))
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "turn_index": index,
                        "question": question[:200],
                        "judge": name,
                        "judge_kind": "gallery-template-in-process",
                        "model": model,
                        "label": label,
                        "verdict": value,
                        "reason": reason,
                    },
                )

        def run(name: str, index: int, values: dict[str, str]) -> None:
            spec = specs[name]
            label, reason, error = judge_label(
                spec, values, model=model, base_url=base_url, api_key=api_key, judge=judge
            )
            if label is None:
                record(name, index, None, None, error, values["question"])
            else:
                record(name, index, label, spec.scores[label], reason, values["question"])

        for index, input_turn in enumerate(input_turns):
            question = str(input_turn.get("text", ""))
            turn = turns[index] if index < len(turns) else None
            answer = str(_as_mapping(turn).get("answer") or "").strip() if turn else ""

            if not answer:
                continue
            action = actions.get(index) or (
                TOOL_CALL if _as_mapping(turn).get("tool_calls") else ANSWER
            )
            if GROUNDEDNESS_SCORE in specs and action != CLARIFY:
                context = groundedness_context(
                    case_input,
                    turns,
                    index,
                    tool_descriptions=descriptions,
                    model_catalog=model_catalog,
                )
                if context:
                    run(
                        GROUNDEDNESS_SCORE,
                        index,
                        {
                            "question": question,
                            "answer": answer,
                            "context": context,
                            "reference": "",
                        },
                    )

        results: list[Evaluation] = []
        for name, rows in per_turn.items():
            if not rows:
                continue
            results.append(
                Evaluation(
                    name=name,
                    value=aggregate([value for _, value, _ in rows]),
                    comment="; ".join(f"turn {i}: {text}" for i, _, text in rows)[:500],
                    metadata={"model": model, "judge": GALLERY_LABEL, "turns": len(rows)},
                )
            )
            if len(input_turns) > 1:
                results.extend(
                    Evaluation(
                        name=f"{name}_turn_{i}",
                        value=value,
                        comment=text[:500],
                        metadata={"model": model, "judge": GALLERY_LABEL},
                    )
                    for i, value, text in rows
                )
        return results

    return evaluate
