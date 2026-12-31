"""Kept MCP connections: state between calls, reconnecting, and use from other event loops."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed script

import asyncio
import json
import socket
import subprocess
import sys
import time

import pytest

from src.mcp_client import connections
from src.mcp_client import plugin as mcp

# Counts calls per process over stdio. Over HTTP it speaks the session protocol directly (as
# Playwright MCP does): one counter per session, and 404 for a session it does not know.
STDIO_SERVER = """
import os
from fastmcp import FastMCP
server = FastMCP("counter")
calls = 0

@server.tool
def count() -> int:
    global calls
    calls += 1
    return calls

@server.tool
def die() -> int:
    os._exit(1)

@server.tool
def fail() -> int:
    raise ValueError("no")

server.run(show_banner=False)
"""

HTTP_SERVER = """
import json, sys, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sessions = {}
TOOL = {"name": "count", "description": "Count.", "inputSchema": {"type": "object"}}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, body=None, headers=()):
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        if data:
            self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(405)

    def do_DELETE(self):
        sessions.pop(self.headers.get("mcp-session-id"), None)
        self.reply(200)

    def do_POST(self):
        message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        method, session = message.get("method"), self.headers.get("mcp-session-id")
        def result(value, headers=()):
            self.reply(200, {"jsonrpc": "2.0", "id": message["id"], "result": value}, headers)
        if method == "initialize":
            session = uuid.uuid4().hex
            sessions[session] = 0
            return result(
                {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "counter", "version": "1"},
                },
                [("mcp-session-id", session)],
            )
        if session is None:
            return self.reply(400)
        if session not in sessions:
            return self.reply(404)
        if "id" not in message:
            return self.reply(202)
        if method == "tools/list":
            return result({"tools": [TOOL]})
        sessions[session] += 1
        return result({"content": [{"type": "text", "text": str(sessions[session])}]})

ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"""


@pytest.fixture(autouse=True)
def _close_connections():
    yield
    connections.close_all()


@pytest.fixture
def stdio_server(tmp_path) -> dict:
    script = tmp_path / "stdio_server.py"
    script.write_text(STDIO_SERVER, encoding="utf-8")
    return {"command": sys.executable, "args": [str(script)]}


@pytest.fixture
def http_server(tmp_path):
    """Start (and restart) the HTTP server on one port; yields ``(url, restart)``."""
    script = tmp_path / "http_server.py"
    script.write_text(HTTP_SERVER, encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    running: list[subprocess.Popen] = []

    def restart() -> None:
        stop()
        running.append(subprocess.Popen([sys.executable, str(script), str(port)]))
        for _ in range(100):
            with socket.socket() as client:
                client.settimeout(0.2)
                if client.connect_ex(("127.0.0.1", port)) == 0:
                    return
            time.sleep(0.1)
        raise RuntimeError("the test server did not start")

    def stop() -> None:
        while running:
            process = running.pop()
            process.kill()
            process.wait()

    restart()
    yield f"http://127.0.0.1:{port}/mcp", restart
    stop()


def _tools(servers: dict) -> dict:
    return {t.name: t for t in asyncio.run(mcp.list_mcp_tools({"mcpServers": servers}, 30))}


def _call(tool) -> str:
    """Call the tool in a new event loop, as a different chat run would."""
    result = asyncio.run(tool.ainvoke({}))
    return result[0]["text"] if isinstance(result, list) else json.dumps(result)


def test_an_http_session_is_kept_between_calls_and_listing_leaves_none_open(http_server):
    url, _ = http_server
    tools = _tools({"web": {"url": url}})
    assert not connections._open_connections
    assert [_call(tools["count"]) for _ in range(3)] == ["1", "2", "3"]


def test_an_expired_http_session_is_replaced_without_an_error(http_server):
    url, restart = http_server
    tools = _tools({"web": {"url": url}})
    assert [_call(tools["count"]) for _ in range(2)] == ["1", "2"]
    restart()
    assert [_call(tools["count"]) for _ in range(2)] == ["1", "2"]


def test_a_dead_stdio_server_restarts_on_the_next_call_and_spares_the_others(stdio_server):
    tools = _tools({"a": stdio_server, "b": stdio_server})
    assert _call(tools["a_count"]) == "1"
    assert _call(tools["b_count"]) == "1"
    assert "failed" in _call(tools["a_die"])
    assert _call(tools["a_count"]) == "1"
    assert _call(tools["b_count"]) == "2"


def test_a_tool_error_keeps_the_connection(stdio_server):
    tools = _tools({"a": stdio_server})
    assert _call(tools["count"]) == "1"
    assert "no" in _call(tools["fail"])
    assert _call(tools["count"]) == "2"


def test_an_unreachable_server_is_a_tool_error(http_server):
    url, _ = http_server
    connection = connections.ServerConnection("web", url, prefix=False, timeout=5)
    loop = connections.background_loop()
    tool = asyncio.run_coroutine_threadsafe(connection.list_tools(), loop).result(20)[0]
    asyncio.run_coroutine_threadsafe(connection.close(), loop).result(20)
    connection._target = "http://127.0.0.1:1/mcp"
    message = asyncio.run(tool.ainvoke({"type": "tool_call", "id": "1", "name": "x", "args": {}}))
    assert message.status == "error"
    assert "could not be reached" in str(message.content)


def test_first_call_and_parallel_calls_pass_the_blocking_check(stdio_server):
    """``langgraph dev`` rejects blocking calls in any event loop, also ours. A fresh process,
    because the libraries import modules during their first call."""
    pytest.importorskip("langgraph_runtime_inmem")
    code = (
        "import asyncio, json, sys\n"
        "from src.mcp_client import plugin as mcp\n"
        "config = {'mcpServers': {'a': json.loads(sys.argv[1])}}\n"
        "tools = {t.name: t for t in asyncio.run(mcp.list_mcp_tools(config, 30))}\n"
        "from langgraph_runtime_inmem.queue import _enable_blockbuster\n"
        "_enable_blockbuster()\n"
        "async def main():\n"
        "    calls = (tools['count'].ainvoke({}) for _ in range(4))\n"
        "    return sorted(r[0]['text'] for r in await asyncio.gather(*calls))\n"
        "print(asyncio.run(main()))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, json.dumps(stdio_server)],
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert done.stdout.strip() == "['1', '2', '3', '4']", done.stderr[-1500:]
