"""Minimal plugin contract.

A plugin is a package with a ``plugin`` module exposing ``PLUGIN = Plugin(...)``. It may
supply tools, a skill description, settings, FastAPI routes and a startup check; every part
is optional. A plugin that is off is never imported, so it adds no tool, prompt text,
connection or import cost.
"""

import importlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class PluginUnavailable(Exception):
    """Raised by a ``startup_check`` when the plugin is enabled but cannot run (for example
    its database is down). ``load_plugins`` skips such a plugin with a warning instead of
    failing the app, so the agent runs without its tools."""


@dataclass(frozen=True)
class Plugin:
    """What a plugin contributes. ``routes`` is a FastAPI router (mounted by ``api/``)."""

    name: str
    tools: list[BaseTool] = field(default_factory=list)
    skill: str = ""
    settings: Any = None
    routes: Any = None
    startup_check: Callable[[], None] | None = None


def load_plugins(registry: Mapping[str, tuple[str, bool]]) -> list[Plugin]:
    """Import each enabled plugin module, run its startup check and return its ``PLUGIN``.

    ``registry`` maps a plugin name to ``(module_path, enabled)``. Disabled entries are
    skipped without importing. Import errors and failing startup checks propagate so a
    broken plugin fails at startup. A ``PluginUnavailable`` from a startup check skips only
    that plugin, with a warning.
    """
    loaded: list[Plugin] = []
    for name, (module_path, enabled) in registry.items():
        if not enabled:
            continue
        plugin = importlib.import_module(module_path).PLUGIN
        if plugin.startup_check is not None:
            try:
                plugin.startup_check()
            except PluginUnavailable as exc:
                logger.warning("plugin %s unavailable, its tools are not registered: %s", name, exc)
                continue
        logger.info("plugin %s loaded", name)
        loaded.append(plugin)
    return loaded
