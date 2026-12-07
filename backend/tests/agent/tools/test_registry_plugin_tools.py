"""Plugin tools go through the same DISABLED_TOOLS filter and name check as discovered tools."""

import pytest
from langchain_core.tools import tool

from src.agent.plugins import Plugin
from src.agent.tools.registry import collect_tools, discover_tools
from src.config.settings import settings


@tool
def plugin_probe_tool() -> str:
    """A plugin tool used only by these tests."""
    return "ok"


PLUGIN_WITH_TOOL = Plugin(name="probe", tools=[plugin_probe_tool])


def test_plugin_tools_are_appended_after_discovered_tools():
    names = [t.name for t in collect_tools([PLUGIN_WITH_TOOL], disabled=())]

    assert names[-1] == "plugin_probe_tool"
    assert names[:-1] == [t.name for t in discover_tools(disabled=())]


def test_disabled_argument_removes_a_plugin_tool():
    names = {t.name for t in collect_tools([PLUGIN_WITH_TOOL], disabled={"plugin_probe_tool"})}

    assert "plugin_probe_tool" not in names


def test_disabled_tools_setting_removes_a_plugin_tool(monkeypatch):
    monkeypatch.setattr(settings, "disabled_tools", "plugin_probe_tool")

    names = {t.name for t in collect_tools([PLUGIN_WITH_TOOL])}

    assert "plugin_probe_tool" not in names


def test_a_plugin_tool_named_like_a_discovered_tool_is_refused():
    @tool("get_prediction")
    def clash() -> str:
        """A plugin tool that reuses a discovered tool's name."""
        return "x"

    with pytest.raises(ValueError, match="Duplicate tool name 'get_prediction'"):
        collect_tools([Plugin(name="clash", tools=[clash])], disabled=())
