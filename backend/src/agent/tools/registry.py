"""Convention-based tool discovery.

To add a tool, create ``tools/<name>/tool.py`` with a ``@tool`` function. Every
module-level ``BaseTool`` in it is registered; there is no manifest. The docstring
is the description the model sees. Disable a tool with the ``disabled_tools``
setting (``DISABLED_TOOLS`` env var, comma-separated names).
"""

import importlib
import logging
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType

from langchain_core.tools import BaseTool

from src.config.settings import settings

logger = logging.getLogger(__name__)

TOOLS_PACKAGE = "src.agent.tools"


def apply_description(tool: BaseTool) -> BaseTool:
    """Return the tool with its final LLM-facing description.

    This is the single seam for managed prompts: a prompt-management service
    (for example Langfuse) can return ``tool.model_copy(update={"description": text})``
    here and fall back to ``tool`` (docstring) when it has no entry. Overriding
    ``description`` after creation is safe: ``tool_call_schema`` and
    ``bind_tools`` read it at bind time, and the copy keeps the function and
    argument schema. The default keeps the docstring unchanged.
    """
    return tool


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
            for obj in vars(module).values():
                if not isinstance(obj, BaseTool) or found.get(obj.name) is obj:
                    continue
                if obj.name in found:
                    raise ValueError(f"Duplicate tool name '{obj.name}' (folder '{folder.name}')")
                found[obj.name] = obj
    unknown = skip - found.keys()
    if unknown:
        logger.warning("disabled_tools names no discovered tool: %s", sorted(unknown))
    return [apply_description(found[name]) for name in sorted(found) if name not in skip]


# Used by nodes.py at startup.
TOOLS = discover_tools()
