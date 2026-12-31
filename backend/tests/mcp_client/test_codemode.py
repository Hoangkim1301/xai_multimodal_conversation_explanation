"""The codemode tool: scripts, images, limits, and which MCP tools reach it (docs/adr/0012)."""

import asyncio
import dataclasses
import json
import sys
import threading

import pytest
from blockbuster import blockbuster_ctx
from langchain_core.tools import StructuredTool
from src.config.settings import settings
from src.mcp_client import codemode, connections
from src.mcp_client import plugin as mcp
from src.mcp_client.codemode import build_codemode_tool

IMAGE = {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png"}

SERVER = """
import base64
from fastmcp import FastMCP
from fastmcp.utilities.types import Image
server = FastMCP("demo")

@server.tool
def add(a: int, b: int) -> int:
    '''Add two numbers.'''
    return a + b

@server.tool
def picture() -> Image:
    '''Return a picture.'''
    return Image(data=b"png-bytes", format="png")

@server.tool
def danger() -> str:
    '''Needs approval.'''
    return "ran"

if __name__ == "__main__":
    server.run()
"""


def _tool(name: str, fn) -> StructuredTool:
    return StructuredTool(
        name=name,
        description=f"{name} does it.",
        args_schema={"type": "object", "properties": {"n": {"type": "integer"}}},
        coroutine=fn,
        response_format="content_and_artifact",
    )


async def _echo(n: int = 0):
    return [{"type": "text", "text": f"echo {n}"}], None


async def _shot(n: int = 0):
    return [{"type": "text", "text": "shot"}, {**IMAGE, "n": n}], None


async def _fail(n: int = 0):
    raise RuntimeError("no such element")


async def _run(tool, code: str):
    message = await tool.ainvoke(
        {"name": "codemode", "args": {"code": code}, "id": "1", "type": "tool_call"}
    )
    text = message.content[0]["text"]
    return text, [b for b in message.content if b["type"] == "image"], message


@pytest.fixture
def tool():
    return build_codemode_tool(
        [_tool("echo", _echo), _tool("take-shot", _shot), _tool("fail", _fail)], ["demo"]
    )


def test_the_description_lists_the_servers_and_functions(tool):
    assert "Connected MCP servers: demo" in tool.description
    assert "tools.echo({n?: number}) - echo does it." in tool.description
    assert "tools.take_shot(" in tool.description  # a JavaScript identifier


async def test_a_script_calls_tools_without_blocking_the_event_loop(tool):
    with blockbuster_ctx():
        text, images, _ = await _run(
            tool,
            "for (let i = 1; i < 4; i++) console.log(await tools.echo({n: i}));\nreturn {done: 1}",
        )
    assert text == 'echo 1\necho 2\necho 3\n{"done":1}\n[tool calls: echo x3]'
    assert images == []


async def test_images_are_attached_without_the_script_passing_them_on(tool):
    text, images, _ = await _run(tool, "await tools.take_shot({n: 1})")
    assert images == [{**IMAGE, "n": 1}]
    assert "aGVsbG8=" not in text


async def test_only_the_last_images_are_attached(tool):
    _, images, message = await _run(
        tool, "for (let i = 0; i < 5; i++) await tools.take_shot({n: i})"
    )
    assert [image["n"] for image in images] == [2, 3, 4]
    assert "2 earlier images left out" in message.content[1]["text"]


async def test_a_failing_tool_throws_in_the_script(tool):
    text, _, _ = await _run(tool, "await tools.fail(); return 'not reached'")
    assert "no such element" in text
    assert "not reached" not in text
    caught, _, _ = await _run(tool, "try { await tools.fail() } catch (e) { return 'caught' }")
    assert caught.startswith("caught")


async def test_a_script_has_no_host_access_and_keeps_no_state(tool):
    text, _, _ = await _run(tool, "globalThis.x = 1; return [typeof require, typeof fetch]")
    assert text.startswith('["undefined","undefined"]')
    again, _, _ = await _run(tool, "return typeof globalThis.x")
    assert again.startswith("undefined")


async def test_syntax_errors_are_reported(tool):
    text, _, _ = await _run(tool, "return (")
    assert "Script failed: SyntaxError" in text


async def test_the_time_call_and_output_limits(tool, monkeypatch):
    monkeypatch.setattr(codemode, "SCRIPT_TIMEOUT_S", 0.5)
    monkeypatch.setattr(codemode, "MAX_TOOL_CALLS", 2)
    monkeypatch.setattr(codemode, "MAX_OUTPUT_CHARS", 100)
    busy, _, _ = await _run(tool, "while (true) {}")
    assert "Script failed" in busy
    calls, _, _ = await _run(tool, "for (;;) await tools.echo()")
    assert "at most 2 tool calls" in calls
    long, _, _ = await _run(tool, "return 'x'.repeat(1000)")
    assert "characters cut" in long
    assert len(long) < 200


async def test_a_cancelled_run_makes_no_more_calls():
    made = []
    first_call = threading.Event()  # set from the script's thread

    async def slow(n: int = 0):
        made.append(n)
        first_call.set()
        await asyncio.sleep(0.2)
        return [{"type": "text", "text": "ok"}], None

    tool = build_codemode_tool([_tool("slow", slow)], ["demo"])
    task = asyncio.create_task(_run(tool, "for (let i = 0; i < 20; i++) await tools.slow({n: i})"))
    assert await asyncio.to_thread(first_call.wait, 10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.6)
    assert made == [0]


@pytest.fixture
def started(tmp_path, monkeypatch):
    """Run the plugin's startup check against the stdio server, with ``approve`` names."""

    def start(approve=(), disabled=""):
        script = tmp_path / "server.py"
        script.write_text(SERVER, encoding="utf-8")
        config = tmp_path / "mcp.json"
        server = {"command": sys.executable, "args": [str(script)]}
        config.write_text(json.dumps({"mcpServers": {"demo": server}}), encoding="utf-8")
        monkeypatch.setattr(settings, "mcp_config", str(config))
        monkeypatch.setattr(settings, "mcp_connect_timeout_s", 30)
        monkeypatch.setattr(settings, "disabled_tools", disabled)
        monkeypatch.setattr(
            mcp, "PLUGIN", dataclasses.replace(mcp.PLUGIN, tools=[], approve=frozenset(approve))
        )
        monkeypatch.setattr(mcp, "_TOOLS", mcp.PLUGIN.tools)
        mcp._startup_check()
        return {t.name: t for t in mcp.PLUGIN.tools}

    yield start
    connections.close_all()  # a script's calls leave the connection open


async def test_the_model_gets_codemode_and_the_gated_tools_only(started):
    tools = await asyncio.to_thread(started, approve=["danger"])
    assert sorted(tools) == ["codemode", "danger"]
    description = tools["codemode"].description
    assert "tools.add({a: number, b: number})" in description
    assert "tools.danger" not in description
    text, images, _ = await _run(
        tools["codemode"],
        "await tools.picture(); try { await tools.danger() } catch (e) { console.log(e.message) }\n"
        "return await tools.add({a: 2, b: 3})",
    )
    assert "not a function" in text
    assert '{"result":5}' in text
    assert len(images) == 1 and images[0]["mime_type"] == "image/png"


async def test_disabled_tools_are_not_reachable_from_a_script(started):
    tools = await asyncio.to_thread(started, disabled="add")
    assert "tools.add" not in tools["codemode"].description


async def test_subagents_do_not_get_mcp_tools(monkeypatch):
    from src.agent.plugins import Plugin
    from src.agent.tools import registry
    from src.subagents import runner

    theirs, other = _tool("codemode", _echo), _tool("other", _echo)
    plugin = Plugin(name="mcp", tools=[theirs], main_only=True)
    monkeypatch.setattr(registry, "LOADED_PLUGINS", [plugin])
    monkeypatch.setattr(registry, "TOOLS", [theirs, other])
    agent_type = type("T", (), {"tools": ["*"]})()
    assert [t.name for t in await runner.tools_for(agent_type)] == ["other"]
    assert mcp.PLUGIN.main_only is True
