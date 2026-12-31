"""Minimal plugin contract.

A plugin is a package with a ``plugin`` module exposing ``PLUGIN = Plugin(...)``. It may
supply tools, a skill description, settings, FastAPI routes and a startup check; every part
is optional. A plugin that is off is never imported, so it adds no tool, prompt text,
connection or import cost.
"""

import importlib
import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


class PluginUnavailable(Exception):
    """Raised by a ``startup_check`` when the plugin is enabled but cannot run (for example
    its database is down). ``load_plugins`` skips such a plugin with a warning instead of
    failing the app, so the agent runs without its tools."""


@dataclass(frozen=True)
class Plugin:
    """What a plugin contributes. ``routes`` is a FastAPI router (mounted by ``api/``).

    ``active`` and ``history`` are per model call, not per process. ``active`` (cached by the
    plugin, it may read a store) decides whether the plugin's tools and ``skill`` are offered
    on that call; None means always. ``history`` rewrites the messages the model sees; the
    stored messages are not changed.
    """

    name: str
    tools: list[BaseTool] = field(default_factory=list)
    skill: str = ""
    settings: Any = None
    routes: Any = None
    startup_check: Callable[[], None] | None = None
    active: Callable[[], bool] | None = None
    history: Callable[[list[BaseMessage]], list[BaseMessage]] | None = None
    approve: frozenset[str] = frozenset()
    """Tool names that pause for the user's approval before they run (docs/adr/0012)."""
    unguarded: bool = False
    """True when ``XAIToolGuard`` lets this plugin's tools through (no model, image or
    FunctionSpec), like ``bash``. Read after the startup check, so tools may be added there."""
    main_only: bool = False
    """True when this plugin's tools are never given to a subagent."""


@dataclass(frozen=True)
class TurnPlugins:
    """What the loaded plugins add to one model call."""

    hidden_tools: frozenset[str] = frozenset()
    """Tool names of inactive plugins: left out of the call's tool list."""
    skills: tuple[str, ...] = ()
    """Skill texts of active plugins, in plugin order."""


def turn_plugins(plugins: Iterable[Plugin]) -> TurnPlugins:
    """Resolve each plugin's ``active`` gate for one model call. A failing gate counts as
    inactive, so a broken store never breaks a turn."""
    hidden: set[str] = set()
    skills: list[str] = []
    for plugin in plugins:
        if _is_active(plugin):
            if plugin.skill:
                skills.append(plugin.skill)
        else:
            hidden.update(tool.name for tool in plugin.tools)
    return TurnPlugins(frozenset(hidden), tuple(skills))


def unguarded_tool_names(plugins: Iterable[Plugin]) -> frozenset[str]:
    """Tool names of the plugins marked ``unguarded``."""
    return frozenset(tool.name for plugin in plugins if plugin.unguarded for tool in plugin.tools)


def _is_active(plugin: Plugin) -> bool:
    if plugin.active is None:
        return True
    try:
        return bool(plugin.active())
    except Exception:
        logger.warning(
            "plugin %s availability check failed; it is left out", plugin.name, exc_info=True
        )
        return False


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
