"""Agent types: ``<root>/<name>/AGENT.md`` with YAML frontmatter and the system prompt as body.

Frontmatter: ``name`` (the folder name), ``description`` (one line: when to delegate), ``tools``
(tool names or ``fnmatch`` globs such as ``mcp_*``), optional ``max_model_calls`` and ``model``.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from src.agent.skills.loader import SkillError, split_frontmatter

logger = logging.getLogger(__name__)

AGENT_FILE = "AGENT.md"
SHIPPED_ROOT = Path(__file__).resolve().parent.parent / "agent" / "subagents"
DEFAULT_MAX_MODEL_CALLS = 25
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")


@dataclass(frozen=True)
class AgentType:
    """One loaded ``AGENT.md``."""

    name: str
    description: str
    prompt: str
    tools: tuple[str, ...]
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS
    model: str | None = None


def parse_agent_type(folder: Path) -> AgentType:
    """Read ``folder/AGENT.md``. Raises ``SkillError`` when it is invalid."""
    meta, body = split_frontmatter(folder / AGENT_FILE)
    name = meta.get("name")
    if not isinstance(name, str) or not _NAME.match(name) or name != folder.name:
        raise SkillError(f"name {name!r} must equal the folder name {folder.name!r}")
    description = meta.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillError("missing description")
    tools = meta.get("tools") or []
    if isinstance(tools, str):
        tools = [tools]
    if not isinstance(tools, list) or not all(isinstance(item, str) for item in tools):
        raise SkillError("tools must be a list of tool names or globs")
    calls = meta.get("max_model_calls", DEFAULT_MAX_MODEL_CALLS)
    if isinstance(calls, bool) or not isinstance(calls, int) or calls < 1:
        raise SkillError("max_model_calls must be a positive integer")
    model = meta.get("model")
    if model is not None and not isinstance(model, str):
        raise SkillError("model must be a string")
    if not body:
        raise SkillError("empty prompt")
    return AgentType(
        name=name,
        description=" ".join(description.split()),
        prompt=body,
        tools=tuple(item.strip() for item in tools if item.strip()),
        max_model_calls=calls,
        model=model.strip() or None if model else None,
    )


def scan_agent_types(root: Path = SHIPPED_ROOT) -> dict[str, AgentType]:
    """The agent types under ``root``. An invalid folder is skipped with a warning."""
    found: dict[str, AgentType] = {}
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        if not (folder / AGENT_FILE).is_file():
            continue
        try:
            agent_type = parse_agent_type(folder)
        except SkillError as exc:
            logger.warning("agent type folder %s skipped: %s", folder, exc)
            continue
        found[agent_type.name] = agent_type
    return found
