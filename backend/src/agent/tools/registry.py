"""Convention-based tool discovery.

To add a tool, create ``tools/<name>/tool.py`` with a ``@tool`` function. Every
module-level ``BaseTool`` in it is registered; there is no manifest. The docstring
is the description the model sees. Disable a tool with the ``disabled_tools``
setting (``DISABLED_TOOLS`` env var, comma-separated names). A tool module may define a
module-level ``ENABLED``; when it is false the module's tools are left out (``genui``).

``load_skill`` is not a discovered tool: ``TOOLS`` ends with it when at least one skill is
available (``src/agent/skills``, docs/adr/0011).
"""

import importlib
import logging
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

from langchain_core.tools import BaseTool

from src.agent.plugins import Plugin, load_plugins
from src.agent.skills import (
    LOAD_SKILL_NAME,
    available_skills,
    build_load_skill_tool,
    scan_skills,
)
from src.config.runtime_config import (
    coding_enabled,
    mcp_enabled,
    memory_enabled,
    rag_enabled,
    subagents_enabled,
)
from src.config.settings import settings

logger = logging.getLogger(__name__)

TOOLS_PACKAGE = "src.agent.tools"


def parse_tool_names(raw: str | Iterable[str] | None) -> set[str]:
    """Split a comma-separated name list (as in ``DISABLED_TOOLS``) into a set."""
    if not raw:
        return set()
    parts = raw.split(",") if isinstance(raw, str) else raw
    return {part.strip() for part in parts if part.strip()}


def discover_tools(
    package: str | ModuleType = TOOLS_PACKAGE, disabled: Iterable[str] | None = None
) -> list[BaseTool]:
    """Import ``<package>.<folder>.tool`` for every tool folder and collect its tools.

    Folders starting with ``_`` and folders without ``tool.py`` are skipped. Import
    errors propagate so a broken tool fails at startup. Two different tools with
    the same name raise ``ValueError``. The result is sorted by tool name.
    """
    pkg = importlib.import_module(package) if isinstance(package, str) else package
    skip = parse_tool_names(settings.disabled_tools if disabled is None else disabled)
    found: dict[str, BaseTool] = {}
    for root in pkg.__path__:
        for folder in sorted(Path(root).iterdir()):
            if not folder.is_dir() or folder.name.startswith("_"):
                continue
            if not (folder / "tool.py").is_file():
                continue
            module = importlib.import_module(f"{pkg.__name__}.{folder.name}.tool")
            if not getattr(module, "ENABLED", True):
                continue
            for obj in vars(module).values():
                if not isinstance(obj, BaseTool) or found.get(obj.name) is obj:
                    continue
                if obj.name in found:
                    raise ValueError(f"Duplicate tool name '{obj.name}' (folder '{folder.name}')")
                found[obj.name] = obj
    unknown = skip - found.keys() - {LOAD_SKILL_NAME}
    if unknown:
        logger.warning("disabled_tools names no discovered tool: %s", sorted(unknown))
    return [found[name] for name in sorted(found) if name not in skip]


def collect_tools(
    plugins: Iterable[Plugin], disabled: Iterable[str] | None = None
) -> list[BaseTool]:
    """Discovered tools followed by the plugins' tools, minus the disabled names.

    Plugin tools get the same ``disabled_tools`` filter and duplicate-name check as
    discovered tools, so a deployment can switch off any tool the same way.
    """
    skip = parse_tool_names(settings.disabled_tools if disabled is None else disabled)
    plugin_tools = [tool for plugin in plugins for tool in plugin.tools]
    plugin_names = {tool.name for tool in plugin_tools}
    discovered = discover_tools(disabled=skip - plugin_names)
    known = {tool.name for tool in discovered}
    for tool in plugin_tools:
        if tool.name in known:
            raise ValueError(f"Duplicate tool name '{tool.name}' (from a plugin)")
        known.add(tool.name)
    return discovered + [tool for tool in plugin_tools if tool.name not in skip]


def with_load_skill(
    tools: list[BaseTool],
    skills: dict | None = None,
    disabled: Iterable[str] | None = None,
) -> list[BaseTool]:
    """``tools`` plus ``load_skill`` when a skill is available for them.

    Skills whose ``requires_tools`` are not all in ``tools`` are left out of the index.
    ``DISABLED_TOOLS`` can switch ``load_skill`` off like any tool.
    """
    skip = parse_tool_names(settings.disabled_tools if disabled is None else disabled)
    if LOAD_SKILL_NAME in skip:
        return tools
    offered = available_skills(scan_skills() if skills is None else skills, [t.name for t in tools])
    load_skill = build_load_skill_tool(offered)
    return tools if load_skill is None else [*tools, load_skill]


# Plugin name -> (module path, enabled). An off plugin is never imported.
PLUGINS = {
    "rag": ("src.rag.plugin", rag_enabled()),
    "coding": ("src.coding.plugin", coding_enabled()),
    "subagents": ("src.subagents.plugin", subagents_enabled()),
    "memory": ("src.memory.plugin", memory_enabled()),
    "mcp": ("src.mcp_client.plugin", mcp_enabled()),
}
LOADED_PLUGINS: list[Plugin] = load_plugins(PLUGINS)

# Used by nodes.py at startup.
TOOLS = with_load_skill(collect_tools(LOADED_PLUGINS))
