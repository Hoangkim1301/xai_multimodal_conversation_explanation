"""Round-trip validator: a different LLM recovers each turn's intent from the user text only."""

from __future__ import annotations

import os
from typing import Any

from .backends import ASK
from .shapes import ALL_INTENTS


def validator_config() -> dict[str, str] | None:
    base = os.environ.get("VALIDATOR_LLM_BASE_URL") or os.environ.get("LLM_BASE_URL")
    key = os.environ.get("VALIDATOR_LLM_API_KEY") or os.environ.get("LLM_API_KEY")
    model = os.environ.get("VALIDATOR_LLM_MODEL") or os.environ.get("AGENT_MODEL")
    if not (base and key and model):
        return None
    return {"base_url": base, "api_key": key, "model": model}


class StubValidator:
    """Echoes the expected intents. Dry-run and unit tests only."""

    name = "stub"
    model = "stub"

    def recover(self, turns: list[str], profile: dict[str, Any], expected: list[dict]) -> list[dict]:
        return [dict(e) for e in expected]


class LLMValidator:
    def __init__(self, config: dict[str, str]) -> None:
        self.model = config["model"]
        self.name = f"openai-compatible:{self.model}"
        self._config = config

    def recover(self, turns: list[str], profile: dict[str, Any], expected: list[dict]) -> list[dict]:
        from langchain_openai import ChatOpenAI
        from pydantic import BaseModel

        class TurnRead(BaseModel):
            intent: str
            label: str | None = None

        class Read(BaseModel):
            turns: list[TurnRead]

        llm = ChatOpenAI(
            model=self._config["model"], base_url=self._config["base_url"],
            api_key=self._config["api_key"], temperature=0,
        ).with_structured_output(Read)
        menu = "\n".join(f"- {k}: user {v}" for k, v in ASK.items() if k in ALL_INTENTS)
        prompt = (
            "A user talks to an assistant about a classifier. For each user message, say which "
            "intent it has and, if it names a target or expected label, that label (else null).\n"
            f"Intents:\n{menu}\n\nModel: {profile['name']}; labels: {profile['classes']}; "
            f"features: {[f['name'] for f in profile['features']]}\n\n"
            + "\n".join(f"Turn {i}: {t}" for i, t in enumerate(turns))
            + "\n\nReturn one entry per turn, in order."
        )
        read = llm.invoke(prompt)
        return [{"intent": t.intent, "label": t.label} for t in read.turns]
