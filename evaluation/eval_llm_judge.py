"""LLM-as-judge scoring for faithfulness and contextualization.

Faithfulness: does the agent's natural-language response accurately reflect
the underlying tool result, without inventing numbers/labels the tool never
returned?

Contextualization: across a multi-turn conversation, does each response stay
coherent with what came before (uses prior context correctly, doesn't
contradict itself, doesn't re-ask for information already given)?

Deliberately does not import backend/src — evaluation/ is meant to be a
standalone harness that exercises the agent from the outside, the same way a
real user (or the frontend) would. Judge LLM configuration is read directly
from environment variables (falling through to the same defaults the backend
uses) rather than importing backend.src.config.settings, so this module has
no dependency on the backend package being importable.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any

_OPENAI_COMPATIBLE_PROVIDERS = {"openai", "openai-compatible", "openai_compatible"}

FAITHFULNESS_PROMPT = """You are auditing an AI assistant that explains machine-learning model predictions.
You will see:
1. The user's question.
2. The RAW tool result the backend computed (ground truth numbers/labels).
3. The assistant's natural-language response to the user.

Judge whether the response is FAITHFUL to the raw tool result: every number,
label, and claim in the response must be traceable to the raw tool result. Do
not penalize the response for adding relevant context, caveats, or plain-language
framing — only penalize it for contradicting the tool result or inventing facts
the tool result does not support.

Score from 0 to 100 (integer). 100 = perfectly faithful, 0 = fabricated/contradicts
the tool result entirely.

Respond with ONLY a JSON object, no other text:
{{"score": <int 0-100>, "reasoning": "<one or two sentences>"}}

USER QUESTION:
{question}

RAW TOOL RESULT:
{tool_result}

ASSISTANT RESPONSE:
{response}
"""

CONTEXTUALIZATION_PROMPT = """You are auditing a multi-turn conversation between a user and an AI assistant
that explains machine-learning model predictions.

Judge whether the assistant's LATEST response is well CONTEXTUALIZED: does it
correctly use information from earlier turns (e.g. an instance discussed
previously, a model named earlier), avoid contradicting its own earlier
statements, and avoid re-asking for information the user already provided?

Score from 0 to 100 (integer). 100 = perfectly contextualized and coherent,
0 = ignores or contradicts the prior conversation entirely.

Respond with ONLY a JSON object, no other text:
{{"score": <int 0-100>, "reasoning": "<one or two sentences>"}}

CONVERSATION SO FAR (oldest first):
{history}

LATEST ASSISTANT RESPONSE TO JUDGE:
{latest_response}
"""


def _create_judge_llm():
    """Build a judge LLM client from environment variables.

    Mirrors backend/src/agent/llm_factory.py's provider selection so the judge
    uses the same kind of endpoint the agent itself is configured with, but
    reads env vars directly to keep evaluation/ importable without the backend
    package on sys.path.
    """
    provider = os.environ.get("LLM_PROVIDER", "ollama").lower().strip()
    model = os.environ.get("AGENT_MODEL", "llama3.1")
    base_url = os.environ.get("LLM_BASE_URL", "http://localhost:11434")
    api_key = os.environ.get("LLM_API_KEY", "")

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        if not api_key:
            raise ValueError("LLM_API_KEY is required when LLM_PROVIDER is openai-compatible")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, base_url=base_url, api_key=api_key, temperature=0)

    from langchain_ollama import ChatOllama

    return ChatOllama(model=model, base_url=base_url, temperature=0)


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    """Best-effort JSON extraction, tolerating markdown code fences the judge
    LLM may wrap its answer in despite the "ONLY a JSON object" instruction."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            text = brace_match.group(0)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {"score": None, "reasoning": f"Judge response was not valid JSON: {raw_text[:200]!r}"}

    score = parsed.get("score")
    if not isinstance(score, (int, float)):
        return {"score": None, "reasoning": f"Judge response missing numeric score: {raw_text[:200]!r}"}

    return {"score": max(0, min(100, int(score))), "reasoning": parsed.get("reasoning", "")}


@dataclass
class JudgeScore:
    score: int | None
    reasoning: str


def score_faithfulness(*, question: str, tool_result: Any, response: str, llm=None) -> JudgeScore:
    llm = llm or _create_judge_llm()
    tool_result_str = json.dumps(tool_result, indent=2, default=str) if not isinstance(tool_result, str) else tool_result
    prompt = FAITHFULNESS_PROMPT.format(question=question, tool_result=tool_result_str, response=response)
    result = llm.invoke(prompt)
    raw_text = result.content if hasattr(result, "content") else str(result)
    if isinstance(raw_text, list):
        raw_text = "".join(b.get("text", "") for b in raw_text if isinstance(b, dict))
    parsed = _parse_judge_json(raw_text)
    return JudgeScore(score=parsed["score"], reasoning=parsed["reasoning"])


def score_contextualization(*, history: list[dict[str, str]], latest_response: str, llm=None) -> JudgeScore:
    llm = llm or _create_judge_llm()
    history_str = "\n".join(f"{turn['role'].upper()}: {turn['content']}" for turn in history)
    prompt = CONTEXTUALIZATION_PROMPT.format(history=history_str, latest_response=latest_response)
    result = llm.invoke(prompt)
    raw_text = result.content if hasattr(result, "content") else str(result)
    if isinstance(raw_text, list):
        raw_text = "".join(b.get("text", "") for b in raw_text if isinstance(b, dict))
    parsed = _parse_judge_json(raw_text)
    return JudgeScore(score=parsed["score"], reasoning=parsed["reasoning"])


def run_judge_evaluation(cases: list[dict[str, Any]], case_transcripts: dict[str, list]) -> dict[str, Any]:
    """Score faithfulness for every tool-using turn and contextualization for
    every turn after the first in multi-turn cases. Returns an aggregate
    summary plus per-case detail, mirroring metrics.ParsingReport.summary()'s
    shape so runner.py can report both side by side.
    """
    llm = _create_judge_llm()

    faithfulness_scores: list[int] = []
    contextualization_scores: list[int] = []
    per_case: dict[str, Any] = {}

    for case in cases:
        transcripts = case_transcripts.get(case["id"], [])
        if not transcripts:
            continue

        case_detail: dict[str, Any] = {"faithfulness": [], "contextualization": []}
        history: list[dict[str, str]] = []

        for turn_spec, transcript in zip(case["turns"], transcripts):
            if transcript.error:
                history.append({"role": "user", "content": turn_spec["user"]})
                history.append({"role": "assistant", "content": f"[error: {transcript.error}]"})
                continue

            # Faithfulness only applies to turns where a tool actually ran —
            # there is no "raw result" to check a plain-text answer against.
            if transcript.tool_calls:
                tool_result_raw = transcript.tool_calls[0].get("result")
                if tool_result_raw is not None:
                    judged = score_faithfulness(
                        question=turn_spec["user"],
                        tool_result=tool_result_raw,
                        response=transcript.ai_text,
                        llm=llm,
                    )
                    case_detail["faithfulness"].append({"score": judged.score, "reasoning": judged.reasoning})
                    if judged.score is not None:
                        faithfulness_scores.append(judged.score)

            if history:  # only score contextualization once there is prior context
                judged = score_contextualization(
                    history=history,
                    latest_response=transcript.ai_text,
                    llm=llm,
                )
                case_detail["contextualization"].append({"score": judged.score, "reasoning": judged.reasoning})
                if judged.score is not None:
                    contextualization_scores.append(judged.score)

            history.append({"role": "user", "content": turn_spec["user"]})
            history.append({"role": "assistant", "content": transcript.ai_text})

        per_case[case["id"]] = case_detail

    def _avg(values: list[int]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    return {
        "faithfulness_avg": _avg(faithfulness_scores),
        "contextualization_avg": _avg(contextualization_scores),
        "n_faithfulness_judged": len(faithfulness_scores),
        "n_contextualization_judged": len(contextualization_scores),
        "per_case": per_case,
    }
