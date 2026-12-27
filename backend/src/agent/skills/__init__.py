"""Agent skills: ``SKILL.md`` folders the model loads on demand with ``load_skill``.

Shipped skills live in this package, one folder per skill. See ``loader.py`` and
docs/adr/0011-load-skill-tool.md.
"""

from src.agent.skills.loader import (
    LOAD_SKILL_NAME,
    Skill,
    SkillError,
    available_skills,
    build_load_skill_tool,
    parse_skill,
    scan_skills,
    skill_loaded,
)

__all__ = [
    "LOAD_SKILL_NAME",
    "Skill",
    "SkillError",
    "available_skills",
    "build_load_skill_tool",
    "parse_skill",
    "scan_skills",
    "skill_loaded",
]
