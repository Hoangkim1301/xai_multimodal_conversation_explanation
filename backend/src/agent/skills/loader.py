"""Skill scanner and the ``load_skill`` tool factory (docs/adr/0011).

A skill is a folder ``<root>/<name>/SKILL.md`` in the Agent Skills format: YAML frontmatter
(``name``, ``description``, optional ``requires_tools``) and a Markdown body. Roots are scanned in
order, and a later root replaces an earlier skill of the same name. The shipped root is this
package; ``SKILLS_DIRS`` adds more (for example ``~/.agents/skills``).

``load_skill`` is built by ``build_load_skill_tool`` and not found by ``discover_tools()``: its
description holds the index of the skills that survive ``requires_tools`` filtering, so the
registry builds it after the other tools are known.
"""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, tool

from src.config.settings import settings

logger = logging.getLogger(__name__)

LOAD_SKILL_NAME = "load_skill"
SKILL_FILE = "SKILL.md"
SHIPPED_ROOT = Path(__file__).resolve().parent
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_MAX_NAME_CHARS = 64


class SkillError(ValueError):
    """A skill folder that cannot be offered (the scanner logs it and skips the folder)."""


@dataclass(frozen=True)
class Skill:
    """One loaded ``SKILL.md``."""

    name: str
    description: str
    body: str
    path: Path
    """The skill's folder."""
    requires_tools: tuple[str, ...] = ()


def split_frontmatter(path: Path) -> tuple[dict, str]:
    """Read a Markdown file with YAML frontmatter: ``(meta, body)``. Raises ``SkillError``.

    Shared by ``SKILL.md`` and the subagent ``AGENT.md`` files (docs/adr/0015)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SkillError(f"cannot read {path.name}: {exc}") from exc
    text = text.lstrip("\ufeff").replace("\r\n", "\n")
    match = re.match(r"---[ \t]*\n(.*?)\n---[ \t]*(?:\n|$)(.*)", text, re.DOTALL)
    if not match:
        raise SkillError("no YAML frontmatter between --- lines")
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise SkillError(f"invalid frontmatter: {exc}") from exc
    if not isinstance(meta, dict):
        raise SkillError("frontmatter is not a mapping")
    return meta, match.group(2).strip()


def parse_skill(folder: Path, max_chars: int) -> Skill:
    """Read ``folder/SKILL.md``. Raises ``SkillError`` when the folder cannot be offered."""
    meta, body = split_frontmatter(folder / SKILL_FILE)
    name = meta.get("name")
    if not isinstance(name, str) or not _NAME.match(name) or len(name) > _MAX_NAME_CHARS:
        raise SkillError(f"invalid name {name!r} (lowercase letters, digits and - only)")
    if name != folder.name:
        raise SkillError(f"name {name!r} differs from the folder name {folder.name!r}")
    description = meta.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillError("missing description")
    requires = meta.get("requires_tools") or []
    if isinstance(requires, str):
        requires = [requires]
    if not isinstance(requires, list) or not all(isinstance(item, str) for item in requires):
        raise SkillError("requires_tools must be a list of tool names")
    if not body:
        raise SkillError("empty body")
    if len(body) > max_chars:
        raise SkillError(f"body has {len(body)} characters, over SKILLS_MAX_CHARS ({max_chars})")
    return Skill(
        name=name,
        description=" ".join(description.split()),
        body=body,
        path=folder,
        requires_tools=tuple(item.strip() for item in requires if item.strip()),
    )


def parse_names(raw: str | Iterable[str] | None) -> set[str]:
    """Split a comma-separated name list (``SKILLS_ALLOW``) into a set."""
    if not raw:
        return set()
    parts = raw.split(",") if isinstance(raw, str) else raw
    return {part.strip() for part in parts if part.strip()}


def parse_roots(raw: str | None) -> list[Path]:
    """Extra skill roots from ``SKILLS_DIRS``: absolute paths separated by ``;`` or ``,``."""
    roots: list[Path] = []
    for part in re.split(r"[;,]", raw or ""):
        part = part.strip()
        if not part:
            continue
        path = Path(part).expanduser()
        if not path.is_absolute():
            logger.warning("SKILLS_DIRS entry %r is not an absolute path; skipped", part)
            continue
        roots.append(path)
    return roots


def scan_skills(
    roots: Iterable[Path] | None = None,
    allow: str | Iterable[str] | None = None,
    max_chars: int | None = None,
) -> dict[str, Skill]:
    """Scan the roots in order and return the skills by name.

    Defaults come from the settings: the shipped root, then ``SKILLS_DIRS``; ``SKILLS_ALLOW``
    narrows the result; ``SKILLS_MAX_CHARS`` caps a body. A later root replaces an earlier skill
    of the same name. A failing folder is skipped with a warning; this never raises.
    """
    if roots is None:
        roots = [SHIPPED_ROOT, *parse_roots(settings.skills_dirs)]
    allowed = parse_names(settings.skills_allow if allow is None else allow)
    limit = settings.skills_max_chars if max_chars is None else max_chars
    found: dict[str, Skill] = {}
    for root in roots:
        try:
            folders = sorted(path for path in Path(root).iterdir() if path.is_dir())
        except OSError as exc:
            logger.warning("skills root %s cannot be read: %s", root, exc)
            continue
        for folder in folders:
            if folder.name.startswith((".", "_")) or not (folder / SKILL_FILE).is_file():
                continue
            try:
                skill = parse_skill(folder, limit)
            except SkillError as exc:
                logger.warning("skill folder %s skipped: %s", folder, exc)
                continue
            if allowed and skill.name not in allowed:
                continue
            if skill.name in found:
                logger.info(
                    "skill %s from %s replaces %s", skill.name, folder, found[skill.name].path
                )
            found[skill.name] = skill
    return found


def available_skills(skills: dict[str, Skill], tool_names: Iterable[str]) -> dict[str, Skill]:
    """The skills whose ``requires_tools`` are all registered."""
    registered = set(tool_names)
    return {
        name: skill for name, skill in skills.items() if set(skill.requires_tools) <= registered
    }


def _loaded_marker(name: str) -> str:
    return f'Skill "{name}" loaded'


def build_load_skill_tool(skills: dict[str, Skill]) -> BaseTool | None:
    """The ``load_skill`` tool, or None when there is no skill to offer.

    Its description is the index (one ``name: description`` line per skill). Calling it returns
    the skill body and the skill's folder; an unknown name returns an error string.
    """
    if not skills:
        return None
    index = "\n".join(f"- {skill.name}: {skill.description}" for skill in skills.values())
    description = (
        "Load the full instructions of a skill by name. Call it before a task that one of these "
        "skills covers, once per conversation, then follow the instructions it returns.\n"
        f"Available skills:\n{index}"
    )

    @tool(LOAD_SKILL_NAME, description=description)
    def load_skill(name: str) -> str:
        skill = skills.get((name or "").strip())
        if skill is None:
            return f"ERROR: unknown skill {name!r}. Available skills: {', '.join(skills)}."
        return f"{_loaded_marker(skill.name)} (folder: {skill.path}).\n\n{skill.body}"

    return load_skill


def skill_loaded(messages: Iterable[BaseMessage], name: str) -> bool:
    """Whether ``load_skill(name)`` was called in ``messages`` (its call or its result is there)."""
    marker = _loaded_marker(name)
    for message in messages:
        if isinstance(message, AIMessage):
            calls = message.tool_calls or []
            if any(_loads(call, name) for call in calls):
                return True
        elif isinstance(message, ToolMessage) and message.name == LOAD_SKILL_NAME:
            if isinstance(message.content, str) and message.content.startswith(marker):
                return True
    return False


def _loads(call: Any, name: str) -> bool:
    args = call.get("args")
    return (
        call.get("name") == LOAD_SKILL_NAME
        and isinstance(args, dict)
        and str(args.get("name", "")).strip() == name
    )
