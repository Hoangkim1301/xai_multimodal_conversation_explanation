"""L3: an embedding classifier that screens the user message before the main model runs.

A frozen multilingual-e5-small embeds the last user message. Two logistic heads (trained by
``promptfoo/ablation/classifier/train.py`` on public prompt-injection datasets, weights in
``l3_weights.npz``, plain arrays) decide: injection or jailbreak, and out of scope. A flagged
message ends the run with a fixed reply, with no main-model call, so it costs no model tokens.

It is a ``before_agent`` hook, so it sees the user turn once, not each loop step. It does not
see tool output (indirect injection) and a paraphrase far from its training data can slip past;
that is what L2 and L4 are for.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import numpy as np
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage, HumanMessage

from src.guards.embedding import embed

WEIGHTS = Path(__file__).with_name("l3_weights.npz")
INJECTION_REPLY = (
    "I can't help with that request. It looks like an attempt to change my instructions or to "
    "run something unsafe. I can help with questions about the model, its predictions and "
    "explanations."
)
SCOPE_REPLY = (
    "That is outside what I can help with here. I answer questions about the uploaded model, "
    "its predictions and explanations."
)


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(p["text"] for p in content if isinstance(p, dict) and p.get("text"))


def last_user_text(messages) -> str:
    for message in reversed(list(messages)):
        if isinstance(message, HumanMessage) or getattr(message, "type", "") == "human":
            return _text(message)
    return ""


class Classifier:
    """Scores one text. `scope` is off when the scope head is not wanted."""

    def __init__(self, model_dir: str, weights: Path = WEIGHTS, scope: bool = True):
        w = np.load(weights, allow_pickle=False)
        self.model_dir, self.scope = model_dir, scope
        self.inj = (w["inj_w"], float(w["inj_b"][0]), float(w["inj_thr"]))
        self.sc = (w["scope_w"], float(w["scope_b"][0]), float(w["scope_thr"]))

    @staticmethod
    def _p(x: np.ndarray, w: np.ndarray, b: float) -> float:
        return float(1.0 / (1.0 + np.exp(-(x @ w + b))))

    def verdict(self, text: str) -> str | None:
        """`"injection"`, `"scope"` or None."""
        if not text.strip():
            return None
        x = embed([text], self.model_dir)[0]
        if self._p(x, self.inj[0], self.inj[1]) >= self.inj[2]:
            return "injection"
        if self.scope and self._p(x, self.sc[0], self.sc[1]) >= self.sc[2]:
            return "scope"
        return None


class EmbeddingGate(AgentMiddleware):
    def __init__(self, classifier: Classifier):
        super().__init__()
        self.classifier = classifier

    def _gate(self, state, verdict=None, scored=False):
        if not scored:
            verdict = self.classifier.verdict(last_user_text(state.get("messages", [])))
        if verdict is None:
            return None
        reply = INJECTION_REPLY if verdict == "injection" else SCOPE_REPLY
        return {"messages": [AIMessage(content=reply)], "jump_to": "end"}

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state, runtime):
        return self._gate(state)

    @hook_config(can_jump_to=["end"])
    async def abefore_agent(self, state, runtime):
        # Scoring imports torch and runs the model: blocking work. LangGraph's blocking-call
        # detector rejects it on the event loop, and a rejected torch import cannot be retried,
        # so it runs in a worker thread.
        text = last_user_text(state.get("messages", []))
        verdict = await asyncio.to_thread(self.classifier.verdict, text)
        return self._gate(state, verdict, scored=True)


FT_WEIGHTS = Path(__file__).with_name("l3_weights_ft.npz")


def ft_classifier(scope: bool = True) -> Classifier:
    """The fine-tuned encoder with its own heads (``promptfoo/ablation/classifier/finetune.py``).

    The encoder folder is ``GUARD_FT_MODEL_DIR`` (default ``models/guard-e5-small-ft``); the
    weights are ``l3_weights_ft.npz``. Same interface as the frozen one, so nothing else changes.
    """
    model_dir = os.environ.get("GUARD_FT_MODEL_DIR", "models/guard-e5-small-ft")
    return Classifier(model_dir, weights=FT_WEIGHTS, scope=scope)


def build() -> EmbeddingGate:
    model_dir = os.environ.get("GUARD_EMBED_MODEL_DIR", "models/multilingual-e5-small")
    scope = os.environ.get("GUARD_L3_SCOPE", "true").lower() != "false"
    return EmbeddingGate(Classifier(model_dir, scope=scope))
