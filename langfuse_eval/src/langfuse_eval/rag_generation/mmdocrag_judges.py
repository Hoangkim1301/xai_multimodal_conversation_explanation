"""Server-template judges run in-process with another judge model (issue #260, phase B).

The Langfuse evaluators "Check Answer Groundedness" and "Answer Relevance" are bound to one model
(their ``modelConfig``: the ``simxai-judge`` connection and ``deepseek-v4.1-flash``), and that
connection lists no other model. A second judge cannot run on the server without changing a shared
evaluator, so this module reads the same template text from the API (GET only), fills the same three
variables the server mapping fills, and sends it to ``JUDGE_INPROC_MODEL``. Rows scored here are
labelled as template judges run in-process, never as the server judges.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langfuse import Evaluation

from langfuse_eval.judge_inprocess import (
    _append_reason,
    _as_mapping,
    _input_fingerprint,
    call_judge,
    parse_verdict,
)
from langfuse_eval.rag_generation.mmdocrag import EVALUATOR_NAMES

PLACEHOLDER = re.compile(r"\{\{(question|context|answer)\}\}")
NO_CONTEXT = "(no tool results)"
VERDICT_WORDS = ("true", "false", "unknown")


def fetch_templates(http: Any) -> dict[str, str]:
    """Template text of the two server evaluators, by name (a GET; nothing is changed)."""
    data = http.get("/api/public/v2/evaluators").get("data", [])
    templates: dict[str, str] = {}
    for item in data:
        name = item.get("name")
        if name not in EVALUATOR_NAMES:
            continue
        prompt = item.get("prompt")
        if isinstance(prompt, list) and prompt:
            templates[name] = str(prompt[0].get("content", ""))
        else:
            templates[name] = str(prompt or "")
    missing = [name for name in EVALUATOR_NAMES if not templates.get(name)]
    if missing:
        raise RuntimeError(f"server evaluator template not found: {missing}")
    return templates


def render(template: str, *, question: str, context: str, answer: str) -> str:
    """Fill the three placeholders in one pass; the filled values are not read again."""
    values = {"question": question, "context": context, "answer": answer}
    return PLACEHOLDER.sub(lambda match: values[match.group(1)], template)


def server_fields(input_mapping: Any, output_payload: Any) -> tuple[str, str, str]:
    """Question, answer and context, as the server mapping reads them.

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


def llm_settings_from_env(environ: Mapping[str, str] | None = None) -> tuple[str, str]:
    """(LLM_BASE_URL, LLM_API_KEY) for the in-process judge; refuses when either is unset."""
    env = os.environ if environ is None else environ
    base_url = env.get("LLM_BASE_URL", "").strip()
    api_key = env.get("LLM_API_KEY", "").strip()
    if not base_url or not api_key:
        raise RuntimeError("in-process judges need LLM_BASE_URL and LLM_API_KEY in the environment")
    return base_url, api_key


def make_template_evaluator(
    templates: Mapping[str, str],
    *,
    model: str,
    base_url: str,
    api_key: str,
    reasons_path: Path | None = None,
    judge: Callable[..., str] = call_judge,
) -> Callable[..., list[Evaluation]]:
    """Item evaluator: one chat call per template, returning categorical verdicts.

    A failed call becomes ``error`` (not a verdict, not a pass). The verdict word is the score
    value, so ``true``/``false`` map to 1/0 and ``unknown`` is no score, as for the server judges.
    """
    if not model:
        raise RuntimeError("the template judge needs JUDGE_INPROC_MODEL")

    def evaluate(
        *, input: Any, output: Any, expected_output: Any = None, **_: Any
    ) -> list[Evaluation]:
        question, answer, context = server_fields(input, output)
        fingerprint = _input_fingerprint(input)
        results: list[Evaluation] = []
        for name in EVALUATOR_NAMES:
            prompt = render(templates[name], question=question, context=context, answer=answer)
            try:
                reply = judge("", prompt, model=model, base_url=base_url, api_key=api_key)
                verdict, reason = parse_verdict(reply)
            except Exception as exc:  # noqa: BLE001 - reported as an error, not a verdict
                verdict, reason = "error", f"judge error: {exc}"
            results.append(
                Evaluation(name=name, value=verdict, comment=f"model={model}; {reason}"[:500])
            )
            if reasons_path is not None:
                _append_reason(
                    reasons_path,
                    {
                        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
                        "input_fingerprint": fingerprint,
                        "question": question[:200],
                        "answer": answer,
                        "tool_results": context,
                        "judge": name,
                        "judge_kind": "template-in-process",
                        "model": model,
                        "verdict": verdict,
                        "reason": reason,
                    },
                )
        return results

    return evaluate
