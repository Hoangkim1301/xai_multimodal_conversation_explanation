"""Langfuse gallery templates (v4.77.0) run in-process by a chosen judge (issue #260, phase B).

LLM-judged, not human-checked. Three scores, each the gallery template text (see
``gallery_templates``) with the gallery's variable mapping:

* ``correctness_langfuse`` (Check Correctness): ``{{assistant_output}}`` = the agent's answer,
  ``{{expected_output}}`` = the benchmark's gold answer (``expected_output.reference``).
* ``groundedness_langfuse`` (Check Answer Groundedness): ``{{input}}`` = the question,
  ``{{output}}`` = the answer, ``{{context}}`` = the tool results the agent read.
* ``relevance_langfuse`` (Check Answer Relevance): ``{{user_input}}`` = the question,
  ``{{assistant_output}}`` = the answer.

Why in-process: the server evaluators named like these hold our older SIMXAI rubrics, not the
gallery text, and are bound to one model. The gallery text has no output-format line of its own
(the server adds one), so a reply-format line is appended here, as ``correctness.py`` does.

The reply must START with one of the template's labels (case-insensitive, whole word). Anything
else is an error: no score and no pass. Scores: correctness true=1, false=0; groundedness
Grounded=1, Somewhat grounded=0.5, Not grounded=0; relevance Relevant=1, Somewhat relevant=0.5,
Not relevant=0.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.gallery_templates import (
    CHECK_ANSWER_GROUNDEDNESS_TEMPLATE,
    CHECK_ANSWER_RELEVANCE_TEMPLATE,
    CHECK_CORRECTNESS_TEMPLATE,
)
from langfuse_eval.judge_inprocess import (
    _append_reason,
    _as_mapping,
    _input_fingerprint,
    call_judge,
)

CORRECTNESS_SCORE = "correctness_langfuse"
GROUNDEDNESS_SCORE = "groundedness_langfuse"
RELEVANCE_SCORE = "relevance_langfuse"
GALLERY_SCORES = (CORRECTNESS_SCORE, GROUNDEDNESS_SCORE, RELEVANCE_SCORE)
GALLERY_LABEL = "Langfuse gallery template (v4.77.0), run in-process"
NO_CONTEXT = "(no tool results)"
PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

REPLY_CORRECTNESS = (
    "\n\nReply with the verdict word first (true or false), then one concise sentence."
)
REPLY_GROUNDEDNESS = (
    "\n\nReply with the label first, exactly one of: Grounded, Somewhat grounded, "
    "Not grounded. Then one concise sentence."
)
REPLY_RELEVANCE = (
    "\n\nReply with the label first, exactly one of: Relevant, Somewhat relevant, "
    "Not relevant. Then one concise sentence."
)


@dataclass(frozen=True)
class GalleryJudge:
    score_name: str
    template: str
    # placeholder name in the template -> key of the values built by ``gallery_values``
    mapping: Mapping[str, str]
    # label -> score value; the labels are the gallery's categories
    scores: Mapping[str, float]
    reply_format: str


JUDGES: tuple[GalleryJudge, ...] = (
    GalleryJudge(
        CORRECTNESS_SCORE,
        CHECK_CORRECTNESS_TEMPLATE,
        {"assistant_output": "answer", "expected_output": "reference"},
        {"true": 1.0, "false": 0.0},
        REPLY_CORRECTNESS,
    ),
    GalleryJudge(
        GROUNDEDNESS_SCORE,
        CHECK_ANSWER_GROUNDEDNESS_TEMPLATE,
        {"input": "question", "output": "answer", "context": "context"},
        {"Grounded": 1.0, "Somewhat grounded": 0.5, "Not grounded": 0.0},
        REPLY_GROUNDEDNESS,
    ),
    GalleryJudge(
        RELEVANCE_SCORE,
        CHECK_ANSWER_RELEVANCE_TEMPLATE,
        {"user_input": "question", "assistant_output": "answer"},
        {"Relevant": 1.0, "Somewhat relevant": 0.5, "Not relevant": 0.0},
        REPLY_RELEVANCE,
    ),
)


def llm_settings_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, str]:
    """(LLM_BASE_URL, LLM_API_KEY) for the in-process judge; refuses when either is unset."""
    env = os.environ if environ is None else environ
    base_url = env.get("LLM_BASE_URL", "").strip()
    api_key = env.get("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("in-process judges need LLM_BASE_URL and LLM_API_KEY in the environment")
    return base_url, api_key


def server_fields(input_mapping: Any, output_payload: Any) -> tuple[str, str, str]:
    """Question, answer and context from one experiment item.

    question <- input ``$.turns[*].text``; answer <- output ``$.transcript.turns[*].answer``;
    context <- output ``$.transcript.turns[*].tool_calls[*].result`` (one line per call result).
    """
    case_input = _as_mapping(input_mapping)
    transcript = _as_mapping(_as_mapping(output_payload).get("transcript"))
    question = "\n".join(
        str(_as_mapping(turn).get("text", "")) for turn in case_input.get("turns") or []
    )
    answers: list[str] = []
    results: list[str] = []
    for turn in transcript.get("turns") or []:
        turn_map = _as_mapping(turn)
        if turn_map.get("answer"):
            answers.append(str(turn_map["answer"]))
        for call in turn_map.get("tool_calls") or []:
            result = _as_mapping(call).get("result")
            if result is not None:
                results.append(
                    result if isinstance(result, str) else json.dumps(result, default=str)
                )
    context = "\n".join(results) if results else NO_CONTEXT
    return question, "\n".join(answers), context


def gallery_values(input_mapping: Any, output_payload: Any, expected_output: Any) -> dict[str, str]:
    question, answer, context = server_fields(input_mapping, output_payload)
    reference = str(_as_mapping(expected_output).get("reference") or "")
    return {"question": question, "answer": answer, "context": context, "reference": reference}


def render(template: str, values: Mapping[str, str]) -> str:
    """Fill every ``{{name}}`` in one pass; the filled values are not read again."""
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def build_prompt(spec: GalleryJudge, values: Mapping[str, str]) -> str:
    filled = {name: values[key] for name, key in spec.mapping.items()}
    return render(spec.template, filled) + spec.reply_format


def parse_label(reply: str, labels: Iterable[str]) -> tuple[str | None, str]:
    """(label, reason) when the reply starts with one of the labels; (None, text) otherwise.

    Strict: the label must be the first word (after optional markdown marks), matched whole and
    case-insensitively, longest label first. Anything else is no label.
    """
    text = (reply or "").strip().lstrip("*_`\"'").strip()
    for label in sorted(labels, key=len, reverse=True):
        match = re.match(re.escape(label) + r"(?![A-Za-z])", text, re.IGNORECASE)
        if match:
            rest = text[match.end() :].lstrip("*_`\"' \t:.,;-—–").strip()
            return label, rest
    return None, text[:200]


def judge_label(
    spec: GalleryJudge,
    values: Mapping[str, str],
    *,
    model: str,
    base_url: str,
    api_key: str,
    judge: Callable[..., str] = call_judge,
) -> tuple[str | None, str, str]:
    """One chat call for one template: ``(label, reason, error)``.

    ``label`` is None when the reply does not start with a label or the call failed; ``error``
    then says why. Correctness without a gold answer is an error, never a call.
    """
    if spec.score_name == CORRECTNESS_SCORE and not values.get("reference"):
        return None, "", "no gold answer for this question"
    try:
        reply = judge(
            "", build_prompt(spec, values), model=model, base_url=base_url, api_key=api_key
        )
    except Exception as exc:  # noqa: BLE001 - reported as an error, never a pass
        return None, "", f"judge error: {exc}"
    label, reason = parse_label(reply, spec.scores)
    if label is None:
        return None, "", f"reply does not start with a label: {reply.strip()[:160]!r}"
    return label, reason, ""


def make_gallery_evaluator(
    *,
    model: str,
    base_url: str,
    api_key: str,
    judges: tuple[GalleryJudge, ...] = JUDGES,
    reasons_path: Path | None = None,
    judge: Callable[..., str] = call_judge,
) -> Callable[..., list[Evaluation]]:
    """Item evaluator: one chat call per gallery template on ``model``.

    A reply that does not start with a label, or a failed call, gives NO score for that metric and
    a reason line (``verdict`` null) in the reasons log. The label is kept in the evaluation's
    metadata, so the item row can show it.
    """
    if not model:
        raise RuntimeError("the gallery judge needs JUDGE_INPROC_MODEL")

    def evaluate(
        *, input: Any, output: Any, expected_output: Any = None, **_: Any
    ) -> list[Evaluation]:
        values = gallery_values(input, output, expected_output)
        fingerprint = _input_fingerprint(input)
        results: list[Evaluation] = []
        for spec in judges:
            label, reason, error = judge_label(
                spec, values, model=model, base_url=base_url, api_key=api_key, judge=judge
            )
            if label is not None:
                results.append(
                    Evaluation(
                        name=spec.score_name,
                        value=spec.scores[label],
                        comment=f"{label}; {reason}"[:500],
                        metadata={"label": label, "model": model, "judge": GALLERY_LABEL},
                    )
                )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "question": values["question"][:200],
                        "judge": spec.score_name,
                        "judge_kind": "gallery-template-in-process",
                        "model": model,
                        "label": label,
                        "verdict": spec.scores[label] if label is not None else None,
                        "reason": reason if label is not None else error,
                    },
                )
        return results

    return evaluate
