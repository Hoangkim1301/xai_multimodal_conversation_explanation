"""Long-lived MCP connections: one per server, opened by the first call and then kept.

A server's state (an open browser page, a login) belongs to its connection, so closing the
connection after each call would lose it. All connections live in one background event loop, because
a connection belongs to the loop that opened it and the tools are listed and called from others.
"""

import asyncio
import atexit
import contextvars
import logging
import threading
from typing import Any

from langchain_core._api import suppress_langchain_beta_warning
from langchain_core.tools import BaseTool, ToolException

logger = logging.getLogger(__name__)

CALL_TIMEOUT_S = 300
_PROBE_TIMEOUT_S = 5
_SHUTDOWN_TIMEOUT_S = 5
# The SDK drops the HTTP status, so a 404 for an unknown session is only known by its message.
_SESSION_EXPIRED = ("session not found", "session terminated")

_loop: asyncio.AbstractEventLoop | None = None
_loop_lock = threading.Lock()
_open_connections: set["ServerConnection"] = set()


def background_loop() -> asyncio.AbstractEventLoop:
    """The event loop that owns every MCP connection, started on first use."""
    global _loop
    with _loop_lock:
        if _loop is None:
            _loop = asyncio.new_event_loop()
            threading.Thread(target=_loop.run_forever, name="mcp-connections", daemon=True).start()
            atexit.register(close_all)
        return _loop


def _allow_blocking() -> None:
    """Exempt the current context from ``langgraph dev``'s blocking-call check (blockbuster).
    The MCP libraries import modules and read files during a call; in our own loop that delays only
    other MCP calls."""
    try:
        from blockbuster.blockbuster import blockbuster_skip
    except ImportError:
        return
    blockbuster_skip.set(True)


def close_all() -> None:
    """Close every open connection, which also stops the stdio servers."""

    async def close() -> None:
        await asyncio.gather(*(c.close() for c in list(_open_connections)), return_exceptions=True)

    if _loop is None or not _open_connections:
        return
    try:
        asyncio.run_coroutine_threadsafe(close(), _loop).result(_SHUTDOWN_TIMEOUT_S)
    except Exception as exc:  # noqa: BLE001 - the process is ending; nothing can handle this
        logger.warning("MCP connections did not close cleanly: %s", type(exc).__name__)


async def _decline(message, response_type, params, context):
    """Answer a server's elicitation request with "decline": the UI has no form for it yet."""
    from fastmcp.client.elicitation import ElicitResult

    return ElicitResult(action="decline")


def _handle_tool_error(error: ToolException) -> Any:
    """The adapter's own error content when it has some, else the message."""
    return getattr(error, "tool_content", None) or str(error)


class _Session:
    """One opened client with its tools. Replaced, never reopened, once the connection is lost."""

    def __init__(self, target: Any, prefix: str | None) -> None:
        from fastmcp import Client
        from fastmcp.client.group import ClientGroup

        with suppress_langchain_beta_warning():
            from langchain.mcp import MCPAdapter

        self.client = Client(target, elicitation_handler=_decline, timeout=CALL_TIMEOUT_S)
        # A group of one gives the tool names their server prefix.
        self.adapter = MCPAdapter(ClientGroup({prefix: self.client}) if prefix else self.client)
        self.tools: dict[str, BaseTool] = {}

    async def open(self) -> None:
        _allow_blocking()
        await self.adapter.__aenter__()
        self.tools = {tool.name: tool for tool in await self.adapter.list_tools()}

    async def alive(self) -> bool:
        try:
            await asyncio.wait_for(
                self.client.list_tools(cache_mode="bypass"), timeout=_PROBE_TIMEOUT_S
            )
        except Exception:  # noqa: BLE001 - any failure means the connection is unusable
            return False
        return True

    async def release(self) -> None:
        """Give up our hold. Calls still running keep the client open until they end."""
        try:
            await self.adapter.__aexit__(None, None, None)
        except Exception as exc:  # noqa: BLE001 - a dead connection fails to close; it is gone
            logger.debug("MCP connection release failed: %s", type(exc).__name__)

    async def close(self) -> None:
        try:
            await self.client.close()
        except Exception as exc:  # noqa: BLE001 - see release
            logger.debug("MCP connection close failed: %s", type(exc).__name__)


class ServerConnection:
    """The kept connection to one MCP server. Its coroutines run in ``background_loop()``."""

    def __init__(self, name: str, target: Any, *, prefix: bool, timeout: float) -> None:
        self.name = name
        self._target = target
        self._prefix = name if prefix else None
        self._timeout = timeout
        self._session: _Session | None = None
        self._lock = asyncio.Lock()

    async def _get_session(self) -> _Session:
        async with self._lock:
            if self._session is None:
                session = _Session(self._target, self._prefix)
                # An empty context: the connection outlives the chat run that happens to open it.
                opening = asyncio.create_task(session.open(), context=contextvars.Context())
                try:
                    await asyncio.wait_for(opening, self._timeout)
                except BaseException:
                    await session.close()
                    raise
                self._session = session
                _open_connections.add(self)
            return self._session

    async def _drop(self, session: _Session) -> None:
        if self._session is session:
            self._session = None
            _open_connections.discard(self)
            await session.release()

    async def close(self) -> None:
        """Disconnect and stop a stdio server. The next call connects again."""
        async with self._lock:
            session, self._session = self._session, None
            _open_connections.discard(self)
            if session is not None:
                await session.close()

    async def list_tools(self) -> list[BaseTool]:
        """The server's tools, each calling through this connection from any event loop."""
        session = await self._get_session()
        return [self._bind(tool) for tool in session.tools.values()]

    def _bind(self, tool: BaseTool) -> BaseTool:
        async def call(**arguments: Any) -> Any:
            future = asyncio.run_coroutine_threadsafe(
                self._call(tool.name, arguments), background_loop()
            )
            return await asyncio.wrap_future(future)

        return tool.model_copy(update={"coroutine": call, "handle_tool_error": _handle_tool_error})

    async def _call(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Call a tool. Only an expired session is retried: the server refused that request, while
        after any other failure the tool may have run already."""
        _allow_blocking()
        for last_attempt in (False, True):
            try:
                session = await self._get_session()
            except Exception as exc:
                raise ToolException(
                    f"MCP server '{self.name}' could not be reached ({type(exc).__name__}). "
                    "Retry later or continue without it."
                ) from exc
            tool = session.tools.get(tool_name)
            if tool is None:
                raise ToolException(f"MCP server '{self.name}' no longer offers '{tool_name}'.")
            try:
                return await tool.coroutine(**arguments)
            except Exception as exc:
                expired = _is_session_expired(exc)
                if expired or (not _is_timeout(exc) and not await session.alive()):
                    logger.info("MCP server %r: connection lost, reconnecting on use", self.name)
                    await self._drop(session)
                if not expired or last_attempt:
                    raise
        raise AssertionError("unreachable")


def _mcp_error(exc: BaseException) -> Any:
    """The ``MCPError`` behind an adapter error, if there is one."""
    from mcp import MCPError

    cause = exc.__cause__ or exc
    return cause if isinstance(cause, MCPError) else None


def _is_session_expired(exc: BaseException) -> bool:
    error = _mcp_error(exc)
    return error is not None and str(error).strip().lower().startswith(_SESSION_EXPIRED)


def _is_timeout(exc: BaseException) -> bool:
    from mcp_types import REQUEST_TIMEOUT

    error = _mcp_error(exc)
    return error is not None and error.code == REQUEST_TIMEOUT
