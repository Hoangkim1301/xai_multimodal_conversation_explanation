"""MCP client plugin: config, startup check, tools through a real (in-process and stdio) server."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import asyncio
import json
import subprocess
import sys

import pytest
from src.agent.plugins import PluginUnavailable, load_plugins
from src.config.settings import Settings, settings
from src.mcp_client import plugin as mcp

SERVER = """
from fastmcp import FastMCP
server = FastMCP("demo")

@server.tool
def add(a: int, b: int) -> int:
    '''Add two numbers.'''
    return a + b

calls = 0

@server.tool
def count() -> int:
    '''Count the calls this server process has seen.'''
    global calls
    calls += 1
    return calls

if __name__ == "__main__":
    server.run()
"""


def _write(tmp_path, data) -> str:
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _stdio_config(tmp_path, *names: str) -> dict:
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    return {
        "mcpServers": {name: {"command": sys.executable, "args": [str(script)]} for name in names}
    }


def _tool(tools, name: str):
    return next(tool for tool in tools if tool.name == name)


def test_mcp_is_off_by_default():
    assert Settings(_env_file=None).mcp_enabled is False
    assert load_plugins({"mcp": ("src.mcp_client.plugin", False)}) == []


def test_importing_the_agent_does_not_import_mcp_client():
    code = (
        "import sys, os; os.environ.pop('MCP_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry, src.agent.graph\n"
        "bad = [m for m in sys.modules if m.split('.')[:2] == ['src', 'mcp_client']]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


@pytest.mark.parametrize("raw", ["", "relative/mcp.json"])
def test_read_config_needs_an_absolute_path(raw):
    with pytest.raises(PluginUnavailable):
        mcp.read_config(raw)


def test_read_config_rejects_missing_bad_and_empty_files(tmp_path):
    with pytest.raises(PluginUnavailable):
        mcp.read_config(str(tmp_path / "missing.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(PluginUnavailable):
        mcp.read_config(str(bad))
    with pytest.raises(PluginUnavailable):
        mcp.read_config(_write(tmp_path, {"mcpServers": {}}))


def test_read_config_returns_the_servers(tmp_path):
    config = {"mcpServers": {"a": {"url": "http://localhost:1/mcp"}}}
    assert mcp.read_config(_write(tmp_path, config)) == config


async def test_in_process_server_tools_list_and_call():
    from fastmcp import FastMCP

    server = FastMCP("demo")

    @server.tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    tools = await mcp.list_mcp_tools(server, 10)
    assert [tool.name for tool in tools] == ["add"]
    result = await tools[0].ainvoke({"a": 1, "b": 2})
    assert "3" in json.dumps(result)


async def test_stdio_servers_are_prefixed_by_server_name(tmp_path):
    config = _stdio_config(tmp_path, "one", "two")
    tools = await mcp.list_mcp_tools(config, 30)
    assert sorted(tool.name for tool in tools) == ["one_add", "one_count", "two_add", "two_count"]
    result = await _tool(tools, "one_add").ainvoke({"a": 2, "b": 5})
    assert "7" in json.dumps(result)


@pytest.mark.parametrize(("names", "tool"), [(["one"], "count"), (["one", "two"], "one_count")])
def test_a_stdio_server_keeps_its_state_between_calls(tmp_path, names, tool):
    # Listed in one event loop and called in another, as the plugin does.
    tools = asyncio.run(mcp.list_mcp_tools(_stdio_config(tmp_path, *names), 30))

    async def call_three_times() -> list[str]:
        return [(await _tool(tools, tool).ainvoke({}))[0]["text"] for _ in range(3)]

    assert asyncio.run(call_three_times()) == ["1", "2", "3"]


async def test_a_failing_server_does_not_take_the_others_down(tmp_path, caplog):
    config = _stdio_config(tmp_path, "one", "two")
    config["mcpServers"]["gone"] = {"command": "definitely-not-a-command-xyz"}
    tools = await mcp.list_mcp_tools(config, 30)
    assert {tool.name for tool in tools} == {"one_add", "one_count", "two_add", "two_count"}
    assert "'gone' skipped" in caplog.text
    result = await _tool(tools, "two_add").ainvoke({"a": 2, "b": 5})
    assert "7" in json.dumps(result)


async def test_when_every_server_fails_the_error_is_raised():
    gone = {"command": "definitely-not-a-command-xyz"}
    with pytest.raises(Exception, match="definitely-not-a-command-xyz|connect|find|exist"):
        await mcp.list_mcp_tools({"mcpServers": {"a": gone, "b": gone}}, 10)


def test_startup_check_fills_the_plugin_tools(tmp_path, monkeypatch):
    path = _write(tmp_path, _stdio_config(tmp_path, "one", "two"))
    monkeypatch.setattr(settings, "mcp_config", path)
    monkeypatch.setattr(settings, "mcp_connect_timeout_s", 30)
    monkeypatch.setattr(mcp, "_TOOLS", mcp.PLUGIN.tools)
    try:
        mcp._startup_check()
        [codemode] = mcp.PLUGIN.tools
        assert codemode.name == "codemode"
        assert "one (functions one_*), two (functions two_*)" in codemode.description
        for name in ("one_add", "one_count", "two_add", "two_count"):
            assert f"tools.{name}(" in codemode.description
    finally:
        mcp.PLUGIN.tools.clear()


def test_startup_check_without_a_reachable_server_is_unavailable(tmp_path, monkeypatch):
    config = {"mcpServers": {"gone": {"command": "definitely-not-a-command-xyz"}}}
    monkeypatch.setattr(settings, "mcp_config", _write(tmp_path, config))
    monkeypatch.setattr(settings, "mcp_connect_timeout_s", 5)
    with pytest.raises(PluginUnavailable):
        mcp._startup_check()
    assert mcp.PLUGIN.tools == []


def test_the_plugin_is_unguarded_and_reads_its_approvals():
    assert mcp.PLUGIN.unguarded is True
    assert mcp.PLUGIN.approve == frozenset(
        n.strip() for n in settings.mcp_approve.split(",") if n.strip()
    )
