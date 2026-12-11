"""Create labelled versions of the agent's system prompt in Langfuse.

The agent reads the prompt ``simxai-system-prompt`` by label (``production`` by default, see
``backend/src/config/prompts.py``). A candidate, for example a shorter prompt, is pushed here
under its own label, then run with ``run --prompt-label <label>``; ``report`` shows the
variants side by side. The name is repeated from the backend because this package never
imports backend code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROMPT_NAME = "simxai-system-prompt"
PRODUCTION_LABEL = "production"
CATALOG_VARIABLE = "{{model_catalog}}"
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class PromptPushError(ValueError):
    """The prompt file or label cannot be pushed."""


@dataclass(frozen=True)
class PromptPush:
    """What was created: the Langfuse version and the size of the text."""

    version: int
    label: str
    characters: int
    words: int


def validate_label(label: str, *, allow_production: bool = False) -> str:
    """A label that is safe in a run name (no ``__``) and does not touch the live prompt."""
    label = label.strip()
    if not _LABEL.fullmatch(label) or "__" in label:
        raise PromptPushError(
            f"invalid label {label!r}: use letters, digits, '.', '_' or '-' (no '__')"
        )
    if label == "latest":
        raise PromptPushError("'latest' is set by Langfuse on every new version")
    if label == PRODUCTION_LABEL and not allow_production:
        raise PromptPushError(
            "'production' is the live prompt; pass --allow-production to move it on purpose"
        )
    return label


def read_prompt_file(path: Path) -> str:
    """The prompt text; it must keep the catalog slot the agent fills in each turn."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PromptPushError(f"{path} is empty")
    if CATALOG_VARIABLE not in text:
        raise PromptPushError(
            f"{path} has no {CATALOG_VARIABLE} slot; without it the catalog is appended at the "
            "end, which changes where the model sees it. Add the slot where it belongs."
        )
    return text


def push_prompt(
    client: Any,
    path: Path,
    label: str,
    *,
    commit_message: str | None = None,
    allow_production: bool = False,
    name: str = PROMPT_NAME,
) -> PromptPush:
    """Create a new version of the prompt ``name`` from ``path`` and give it ``label``.

    With another ``name`` the prompt is a separate one (for example the coding prompt, selected
    by ``SYSTEM_PROMPT_NAME``), so ``production`` is allowed: it is not the live system prompt.
    """
    name = name.strip()
    if not name:
        raise PromptPushError("the prompt name is empty")
    label = validate_label(label, allow_production=allow_production or name != PROMPT_NAME)
    text = read_prompt_file(path)
    created = client.create_prompt(
        name=name,
        prompt=text,
        labels=[label],
        type="text",
        commit_message=commit_message or f"{label}: from {path.name}",
    )
    return PromptPush(
        version=int(created.version), label=label, characters=len(text), words=len(text.split())
    )
