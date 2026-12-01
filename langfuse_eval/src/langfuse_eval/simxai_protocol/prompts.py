"""Prompts and output parsers for the SimXAI LLM-as-a-judge evaluation protocol.

Ported verbatim in spirit and rubric from https://github.com/bach-mr/SimXAI:
  - ``evaluation_suite/llm-as-a-judge/evaluate_faithfulness.py``
  - ``evaluation_suite/llm-as-a-judge/evaluate_context_relevance.py``
  - ``evaluation_suite/llm-as-a-judge/evaluate_contextual_coherence.py``
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 1. Faithfulness (preserved vs. not_preserved)
# ---------------------------------------------------------------------------

FAITHFULNESS_SYSTEM_PROMPT = (
    "You are an expert evaluator. Compare an AGENT_RESPONSE against a RULE_ANSWER "
    "for a given USER QUESTION.\n"
    "Determine whether the AGENT_RESPONSE preserves the key information, decision, "
    "values, or meaning of the RULE_ANSWER.\n"
    "If the AGENT_RESPONSE adds polite wording or rephrases slightly without changing "
    "meaning, that is STILL preserved.\n"
    "If the AGENT_RESPONSE omits critical values/decisions, contradicts the RULE_ANSWER, "
    "or answers something else, mark it as not_preserved.\n"
    "Respond with ONLY one word: preserved or not_preserved."
)

FAITHFULNESS_RETRY_SYSTEM_PROMPT = (
    "Output ONLY one word: preserved or not_preserved. No other words."
)


def build_faithfulness_user_prompt(
    user_question: str,
    tool_responses: str,
    agent_response: str,
) -> str:
    """Build the user message for the SimXAI Faithfulness judge."""
    return (
        f"USER QUESTION:\n{user_question}\n\n"
        f"RULE_ANSWER (tool responses):\n{tool_responses}\n\n"
        f"AGENT_RESPONSE:\n{agent_response}\n\n"
        "Answer ONLY with: preserved or not_preserved"
    )


def parse_faithfulness_label(raw_text: str) -> str | None:
    """Normalize a judge reply to ``'preserved'``, ``'not_preserved'``, or ``None``."""
    cleaned = (raw_text or "").strip().lower().strip("`*\"'.,:;! ")
    if not cleaned:
        return None
    if cleaned in {"not_preserved", "not preserved"}:
        return "not_preserved"
    if cleaned == "preserved":
        return "preserved"
    if re.search(r"\bnot[_\s]+preserved\b", cleaned):
        return "not_preserved"
    if re.search(r"\bpreserved\b", cleaned):
        return "preserved"
    return None


# ---------------------------------------------------------------------------
# 2. Contextualization Stage 1 — Context Relevance / Dependency (0 vs 1)
# ---------------------------------------------------------------------------

CONTEXT_RELEVANCE_SYSTEM_PROMPT = (
    "You are a classifier that determines whether a user's question requires "
    "previous conversation context to be properly understood and answered.\n"
    "Label 1 if the user's question depends on earlier turns (for example: pronouns "
    "like 'it', 'that', 'this instance', 'those features', follow-up comparisons, or "
    "implicit references to an earlier prediction/explanation).\n"
    "Label 0 if the user's question is self-contained and can be understood without "
    "previous turns.\n"
    "Respond ONLY with a single digit: 0 or 1."
)


def build_context_relevance_user_prompt(user_question: str) -> str:
    """Build the user message for the SimXAI Context Relevance classifier."""
    return (
        f"USER QUESTION:\n{user_question}\n\n"
        "Does this question require previous conversation context? "
        "Respond ONLY with 0 (no) or 1 (yes)."
    )


def parse_context_relevance_label(raw_text: str) -> int | None:
    """Parse ``0`` or ``1`` from the Context Relevance judge reply."""
    cleaned = (raw_text or "").strip().strip("`*\"'.,:;! ")
    if cleaned in {"0", "1"}:
        return int(cleaned)
    match = re.search(r"\b([01])\b", cleaned)
    if match:
        return int(match.group(1))
    return None


# ---------------------------------------------------------------------------
# 3. Contextualization Stage 2 — Contextual Coherence (JSON boolean + reason)
# ---------------------------------------------------------------------------

CONTEXTUAL_COHERENCE_SYSTEM_PROMPT = (
    "You are an expert evaluator assessing the contextual coherence of an AI "
    "assistant's response in a multi-turn XAI conversation.\n"
    "Evaluate whether the AGENT RESPONSE is:\n"
    "1. Logically unified with the preceding conversation history,\n"
    "2. Semantically relevant to the CURRENT USER QUESTION and its contextual references,\n"
    "3. Historically consistent (does not contradict or forget earlier turns).\n\n"
    'Respond STRICTLY with valid JSON in this exact schema: '
    '{"coherent": true or false, "explanation": "brief one-sentence reason"}.'
)


@dataclass(frozen=True)
class HistoryTurn:
    """One prior turn in the conversation history."""

    user_question: str
    agent_response: str


def format_conversation_history(history: Sequence[HistoryTurn]) -> str:
    """Render prior turns in the format expected by the Contextual Coherence judge."""
    if not history:
        return "(no prior conversation history)"
    parts: list[str] = []
    for idx, turn in enumerate(history, start=1):
        parts.append(f"Turn {idx} User: {turn.user_question}")
        parts.append(f"Turn {idx} Agent: {turn.agent_response}")
    return "\n".join(parts)


def build_contextual_coherence_user_prompt(
    history: Sequence[HistoryTurn],
    current_question: str,
    agent_response: str,
) -> str:
    """Build the user message for the SimXAI Contextual Coherence judge."""
    formatted_history = format_conversation_history(history)
    return (
        f"CONVERSATION HISTORY:\n{formatted_history}\n\n"
        f"CURRENT USER QUESTION:\n{current_question}\n\n"
        f"AGENT RESPONSE:\n{agent_response}\n\n"
        'Output ONLY valid JSON: {"coherent": true|false, "explanation": "..."}'
    )


def parse_contextual_coherence_json(raw_text: str) -> tuple[bool | None, str]:
    """Parse ``{"coherent": bool, "explanation": str}`` from the judge reply."""
    text = (raw_text or "").strip()
    if not text:
        return None, "empty judge reply"

    # Strip optional markdown code fences.
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        brace = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
        if brace:
            candidate = brace.group(0)

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        # Fallback regex for minor formatting slips.
        bool_match = re.search(r'"?coherent"?\s*:\s*(true|false)', text, flags=re.IGNORECASE)
        if bool_match:
            coherent = bool_match.group(1).lower() == "true"
            return coherent, text[:300]
        return None, f"unparseable JSON: {text[:200]!r}"

    if not isinstance(parsed, dict) or "coherent" not in parsed:
        return None, f"missing 'coherent' key: {text[:200]!r}"

    raw_val = parsed["coherent"]
    if isinstance(raw_val, bool):
        coherent_val: bool | None = raw_val
    elif isinstance(raw_val, str) and raw_val.strip().lower() in {"true", "false"}:
        coherent_val = raw_val.strip().lower() == "true"
    elif isinstance(raw_val, (int, float)) and raw_val in (0, 1):
        coherent_val = bool(raw_val)
    else:
        return None, f"invalid 'coherent' value: {raw_val!r}"

    explanation = str(parsed.get("explanation") or "").strip()
    return coherent_val, explanation
