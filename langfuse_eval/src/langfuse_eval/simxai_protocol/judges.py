"""OpenAI-compatible LLM-as-a-judge runners for the SimXAI evaluation protocol.

Reuses ``langfuse_eval.judge_inprocess.call_judge`` so any OpenAI-compatible
endpoint (vLLM, Ollama, OpenAI, corporate gateway) works without requiring local
HuggingFace ``transformers`` weights.

Also provides ``make_simxai_protocol_evaluator()`` so the three SimXAI paper
judges can be attached directly to ``simxai-langfuse-eval run --simxai-judges``.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langfuse_eval.judge_inprocess import DEFAULT_MODEL, call_judge
from langfuse_eval.simxai_protocol.prompts import (
    CONTEXT_RELEVANCE_SYSTEM_PROMPT,
    CONTEXTUAL_COHERENCE_SYSTEM_PROMPT,
    FAITHFULNESS_RETRY_SYSTEM_PROMPT,
    FAITHFULNESS_SYSTEM_PROMPT,
    HistoryTurn,
    build_context_relevance_user_prompt,
    build_contextual_coherence_user_prompt,
    build_faithfulness_user_prompt,
    parse_context_relevance_label,
    parse_contextual_coherence_json,
    parse_faithfulness_label,
)

# Signature matching ``call_judge(system, user, *, model, base_url, api_key)``.
JudgeCaller = Callable[..., str]


@dataclass(frozen=True)
class JudgeConfig:
    """Connection settings for the SimXAI LLM-as-a-judge client."""

    model: str
    base_url: str
    api_key: str

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> JudgeConfig:
        resolved_base = (base_url or os.environ.get("LLM_BASE_URL", "")).strip()
        resolved_key = (api_key or os.environ.get("LLM_API_KEY", "")).strip()
        resolved_model = (
            model or os.environ.get("JUDGE_INPROC_MODEL", "") or DEFAULT_MODEL
        ).strip()
        if not resolved_base or not resolved_key:
            raise RuntimeError(
                "SimXAI protocol judges require LLM_BASE_URL and LLM_API_KEY "
                "(or --judge-base-url / --judge-api-key)."
            )
        return cls(model=resolved_model, base_url=resolved_base, api_key=resolved_key)


@dataclass(frozen=True)
class FaithfulnessResult:
    label: str  # "preserved", "not_preserved", or "error"
    raw_response: str


@dataclass(frozen=True)
class ContextRelevanceResult:
    relevant: int | None  # 0, 1, or None on parse/call error
    raw_response: str


@dataclass(frozen=True)
class ContextualCoherenceResult:
    coherent: bool | None  # True, False, or None when skipped/error
    explanation: str
    skipped: bool = False
    raw_response: str = ""


class SimXAIJudgeClient:
    """Runs the three SimXAI paper LLM-as-a-judge evaluations over HTTP."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        caller: JudgeCaller = call_judge,
    ) -> None:
        self._config = config
        self._caller = caller

    @property
    def model(self) -> str:
        return self._config.model

    def _invoke(self, system: str, user: str) -> str:
        return self._caller(
            system,
            user,
            model=self._config.model,
            base_url=self._config.base_url,
            api_key=self._config.api_key,
        )

    def evaluate_faithfulness(
        self,
        *,
        user_question: str,
        tool_responses: str,
        agent_response: str,
    ) -> FaithfulnessResult:
        """Judge whether ``agent_response`` preserves ``tool_responses``."""
        user_prompt = build_faithfulness_user_prompt(
            user_question=user_question,
            tool_responses=tool_responses,
            agent_response=agent_response,
        )
        try:
            raw = self._invoke(FAITHFULNESS_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:  # noqa: BLE001
            return FaithfulnessResult(label="error", raw_response=f"judge error: {exc}")

        parsed = parse_faithfulness_label(raw)
        if parsed is not None:
            return FaithfulnessResult(label=parsed, raw_response=raw)

        # Upstream retry prompt fallback when the first reply isn't a single token.
        try:
            retry_raw = self._invoke(FAITHFULNESS_RETRY_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:  # noqa: BLE001
            return FaithfulnessResult(label="error", raw_response=f"retry error: {exc}")

        retry_parsed = parse_faithfulness_label(retry_raw)
        if retry_parsed is not None:
            return FaithfulnessResult(label=retry_parsed, raw_response=retry_raw)
        return FaithfulnessResult(label="error", raw_response=retry_raw)

    def evaluate_context_relevance(self, *, user_question: str) -> ContextRelevanceResult:
        """Classify whether ``user_question`` requires previous conversation context (0 or 1)."""
        user_prompt = build_context_relevance_user_prompt(user_question)
        try:
            raw = self._invoke(CONTEXT_RELEVANCE_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:  # noqa: BLE001
            return ContextRelevanceResult(relevant=None, raw_response=f"judge error: {exc}")
        return ContextRelevanceResult(
            relevant=parse_context_relevance_label(raw),
            raw_response=raw,
        )

    def evaluate_contextual_coherence(
        self,
        *,
        history: Sequence[HistoryTurn],
        current_question: str,
        agent_response: str,
    ) -> ContextualCoherenceResult:
        """Judge whether ``agent_response`` is contextually coherent with ``history``."""
        user_prompt = build_contextual_coherence_user_prompt(
            history=history,
            current_question=current_question,
            agent_response=agent_response,
        )
        try:
            raw = self._invoke(CONTEXTUAL_COHERENCE_SYSTEM_PROMPT, user_prompt)
        except Exception as exc:  # noqa: BLE001
            return ContextualCoherenceResult(
                coherent=None,
                explanation=f"judge error: {exc}",
                raw_response=str(exc),
            )
        coherent, explanation = parse_contextual_coherence_json(raw)
        return ContextualCoherenceResult(
            coherent=coherent,
            explanation=explanation,
            raw_response=raw,
        )


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump(mode="json")
        return dumped if isinstance(dumped, Mapping) else {}
    return {}


def _format_turn_tool_responses(turn_map: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for call in turn_map.get("tool_calls") or []:
        call_map = _as_mapping(call)
        name = str(call_map.get("name") or "tool")
        result = call_map.get("result")
        if result is not None:
            parts.append(f"{name}: {result}")
        else:
            err = call_map.get("error") or call_map.get("error_kind") or "failed"
            parts.append(f"{name}: FAILED ({err})")
    return "\n".join(parts)


def make_simxai_protocol_evaluator(
    *,
    config: JudgeConfig | None = None,
    caller: JudgeCaller = call_judge,
) -> Callable[..., list[dict[str, Any]]]:
    """Langfuse-compatible item evaluator computing the SimXAI protocol judges.

    Attaches up to three scores to each experiment item:
      - ``simxai_faithfulness``: ``preserved`` / ``not_preserved`` / ``not_applicable`` / ``error``
      - ``simxai_context_relevance``: ``0`` / ``1`` / ``error`` (evaluated on the final turn)
      - ``simxai_contextual_coherence``: ``true`` / ``false`` / ``not_applicable`` / ``error``
        (only evaluated when the turn is context-dependent and prior history exists)
    """
    client = SimXAIJudgeClient(config or JudgeConfig.from_env(), caller=caller)

    def evaluate(
        *,
        input: Any,
        output: Any,
        expected_output: Any = None,
        metadata: Any = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        case_input = _as_mapping(input)
        payload = _as_mapping(output)
        transcript = _as_mapping(payload.get("transcript"))
        turns = list(transcript.get("turns") or [])
        input_turns = list(case_input.get("turns") or [])

        if not turns:
            return [
                {
                    "name": "simxai_faithfulness",
                    "value": "not_applicable",
                    "comment": "no transcript turns",
                }
            ]

        # Build aligned (question, tool_responses, answer) per turn.
        aligned: list[tuple[str, str, str]] = []
        for idx, raw_turn in enumerate(turns):
            tmap = _as_mapping(raw_turn)
            q = str(tmap.get("user_message") or "")
            if not q and idx < len(input_turns):
                q = str(_as_mapping(input_turns[idx]).get("text") or "")
            tools_txt = _format_turn_tool_responses(tmap)
            ans = str(tmap.get("answer") or "")
            aligned.append((q, tools_txt, ans))

        scores: list[dict[str, Any]] = []

        # 1. Faithfulness: evaluate all turns that produced tool responses;
        # item passes only if every tool-backed turn is preserved.
        tool_backed = [(q, tr, ans) for q, tr, ans in aligned if tr]
        if not tool_backed:
            scores.append(
                {
                    "name": "simxai_faithfulness",
                    "value": "not_applicable",
                    "comment": f"model={client.model}; no tool responses to verify",
                }
            )
        else:
            verdicts = [
                client.evaluate_faithfulness(
                    user_question=q, tool_responses=tr, agent_response=ans
                )
                for q, tr, ans in tool_backed
            ]
            labels = [v.label for v in verdicts]
            if any(lbl == "error" for lbl in labels):
                agg = "error"
            elif all(lbl == "preserved" for lbl in labels):
                agg = "preserved"
            else:
                agg = "not_preserved"
            preserved_n = sum(1 for lbl in labels if lbl == "preserved")
            scores.append(
                {
                    "name": "simxai_faithfulness",
                    "value": agg,
                    "comment": f"model={client.model}; {preserved_n}/{len(labels)} turns preserved",
                }
            )

        # 2. Contextualization (Stage 1 + Stage 2 on the final turn when history exists).
        last_q, _, last_ans = aligned[-1]
        ctx_rel = client.evaluate_context_relevance(user_question=last_q)
        scores.append(
            {
                "name": "simxai_context_relevance",
                "value": str(ctx_rel.relevant) if ctx_rel.relevant is not None else "error",
                "comment": f"model={client.model}; raw={ctx_rel.raw_response[:120]}",
            }
        )

        if len(aligned) >= 2 and ctx_rel.relevant == 1:
            history = [HistoryTurn(q, ans) for q, _, ans in aligned[:-1]]
            coh = client.evaluate_contextual_coherence(
                history=history,
                current_question=last_q,
                agent_response=last_ans,
            )
            coh_val = (
                "true"
                if coh.coherent is True
                else ("false" if coh.coherent is False else "error")
            )
            scores.append(
                {
                    "name": "simxai_contextual_coherence",
                    "value": coh_val,
                    "comment": f"model={client.model}; {coh.explanation}"[:500],
                }
            )
        else:
            reason = (
                "single-turn item"
                if len(aligned) < 2
                else "final turn is self-contained (context_relevance=0)"
            )
            scores.append(
                {
                    "name": "simxai_contextual_coherence",
                    "value": "not_applicable",
                    "comment": f"model={client.model}; {reason}",
                }
            )

        return scores

    return evaluate
