"""The ``codemode`` tool: the model calls MCP tools from a JavaScript script (docs/adr/0012).

The script runs in QuickJS (``quickjs-rs``), which has no file, network or module access: it can
only call the functions under ``tools``. The model gets back what the script returns and logs.
Images returned by the tools it called are attached to the result by the host, so a script does not
have to pass them on.

Each run has its own thread and a fresh JavaScript context, so a busy script delays nothing else
and no state is left for the next run.
"""

import asyncio
import json
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool, ToolException

CODEMODE_TOOL_NAME = "codemode"

SCRIPT_TIMEOUT_S = 60.0  # JavaScript time only; waiting for a tool does not count
MEMORY_LIMIT_BYTES = 64 * 1024 * 1024
MAX_TOOL_CALLS = 50
MAX_OUTPUT_CHARS = 20_000
MAX_IMAGES = 3
_MAX_DESCRIPTION_CHARS = 160

_DESCRIPTION = """Run JavaScript that calls the tools of the connected MCP servers. This is the only
way to use them: they are functions on `tools` inside the script, not tools you can call directly.

The code is the body of an async function. Use `await` for every call and `return` (or
`console.log`) what you want to read; anything else is lost. A tool resolves to its text, or to an
object when the server returns structured data, and throws when it fails. Images a tool returns
(such as screenshots) are shown to you automatically after the script ends. A tool told to save its
image to a file returns no image, so leave the file name out when you want to see it. Calls made
before an error are not undone. Nothing else is available: no `require`, `fetch`, timers or files, and no
variables are kept between runs.

{servers}

Functions:
{functions}"""


def _identifier(name: str) -> str:
    """``name`` as a JavaScript identifier."""
    return re.sub(r"\W", "_", name) if not name[:1].isdigit() else "_" + re.sub(r"\W", "_", name)


def _js_names(tools: Sequence[BaseTool]) -> dict[str, BaseTool]:
    names: dict[str, BaseTool] = {}
    for tool in tools:
        base = name = _identifier(tool.name)
        number = 2
        while name in names:
            name, number = f"{base}_{number}", number + 1
        names[name] = tool
    return names


def _type_name(schema: dict[str, Any]) -> str:
    if "enum" in schema:
        return "|".join(json.dumps(value) for value in schema["enum"])
    kind = schema.get("type")
    if kind == "array":
        return f"{_type_name(schema.get('items') or {})}[]"
    if isinstance(kind, list):
        return "|".join(kind)
    return {"integer": "number", None: "any"}.get(kind, kind)


def _signature(name: str, tool: BaseTool) -> str:
    """One line: ``tools.name({a: string, b?: number}) - first line of the description``."""
    schema = tool.args_schema if isinstance(tool.args_schema, dict) else {}
    required = set(schema.get("required", ()))
    args = ", ".join(
        f"{key}{'' if key in required else '?'}: {_type_name(value)}"
        for key, value in schema.get("properties", {}).items()
    )
    summary = (tool.description or "").strip().split("\n", 1)[0][:_MAX_DESCRIPTION_CHARS]
    return f"- tools.{name}({'{' + args + '}' if args else ''})" + (
        f" - {summary}" if summary else ""
    )


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
        if not (isinstance(block, dict) and block.get("type") == "image")
    )


def _cut(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    half = MAX_OUTPUT_CHARS // 2
    return f"{text[:half]}\n[... {len(text) - 2 * half} characters cut ...]\n{text[-half:]}"


class _Run:
    """What one script did: its logs, its tool calls and the images they returned."""

    def __init__(self, tools: dict[str, BaseTool]) -> None:
        self.tools = tools
        self.logs: list[str] = []
        self.calls: list[str] = []
        self.images: list[dict[str, Any]] = []
        self.cancelled = False

    async def call(self, name: str, arguments: Any = None) -> Any:
        """The host side of ``tools.<name>``. Returns ``{"value"}`` or ``{"error"}``: the error
        is thrown by the script's side, so its message reaches the script."""
        if self.cancelled:
            return {"error": "the run was cancelled"}
        tool = self.tools.get(name)
        if tool is None:
            return {"error": f"tools.{name} does not exist"}
        if len(self.calls) >= MAX_TOOL_CALLS:
            return {"error": f"a script can make at most {MAX_TOOL_CALLS} tool calls"}
        self.calls.append(name)
        try:
            message: ToolMessage = await tool.ainvoke(
                {
                    "name": tool.name,
                    "args": arguments or {},
                    "id": f"codemode-{uuid.uuid4().hex}",
                    "type": "tool_call",
                }
            )
        except Exception as exc:  # noqa: BLE001 - the script and then the model read it
            return {"error": f"{type(exc).__name__}: {exc}"}
        if isinstance(message.content, list):
            self.images += [
                block
                for block in message.content
                if isinstance(block, dict) and block.get("type") == "image"
            ]
        text = _text_of(message.content)
        if message.status == "error":
            return {"error": text}
        structured = (message.artifact or {}).get("structured_content")
        return {"value": text if structured is None else structured}

    async def evaluate(self, code: str) -> str:
        """Run ``code`` in a new QuickJS context and return the text for the model."""
        from quickjs_rs import JSError, QuickJSError, Runtime

        with (
            Runtime(memory_limit=MEMORY_LIMIT_BYTES) as runtime,
            runtime.new_context(timeout=SCRIPT_TIMEOUT_S) as context,
        ):
            context.register("__call", self.call, is_async=True)
            context.register("__log", self.logs.append, is_async=False)
            context.eval(_prelude(self.tools))
            try:
                value = await context.eval_async(
                    f"__format((await (async () => {{\n{code}\n}})()))"
                )
            except JSError as exc:
                return self._report(None, f"{exc.name}: {exc.message}")
            except QuickJSError as exc:
                return self._report(None, f"{type(exc).__name__}: {exc}")
        return self._report(value, None)

    def _report(self, value: str | None, error: str | None) -> str:
        parts = [*self.logs]
        if value:
            parts.append(value)
        if error:
            parts.append(f"Script failed: {error}")
        made = ", ".join(f"{name} x{count}" for name, count in Counter(self.calls).items())
        parts.append(f"[tool calls: {made or 'none'}]")
        return _cut("\n".join(parts))


def _prelude(tools: dict[str, BaseTool]) -> str:
    return f"""
const tools = Object.freeze(Object.fromEntries({json.dumps(list(tools))}.map((name) => [
    name,
    async (args) => {{
        const result = await __call(name, args ?? {{}});
        if (result.error !== undefined) throw new Error(result.error);
        return result.value;
    }},
])));
const __format = (value) =>
    value === undefined ? "" : typeof value === "string" ? value : JSON.stringify(value);
const console = Object.freeze(Object.fromEntries(["log", "info", "warn", "error", "debug"].map(
    (level) => [level, (...values) => {{ __log(values.map(__format).join(" ")); }}],
)));
"""


def _run_in_thread(run: _Run, code: str) -> str:
    """Run the script in this worker thread, with an event loop of its own."""
    from src.mcp_client.connections import _allow_blocking

    # The engine reads its .wasm files and the new loop opens sockets; only this thread waits.
    _allow_blocking()
    return asyncio.run(run.evaluate(code))


def build_codemode_tool(tools: Sequence[BaseTool], servers: Sequence[str]) -> BaseTool:
    """The ``codemode`` tool over ``tools``. Needs ``quickjs-rs``."""
    import quickjs_rs  # noqa: F401 - fail at startup, not on the first call

    functions = _js_names(tools)

    async def codemode(code: str) -> tuple[list[dict[str, Any]], None]:
        run = _Run(functions)
        try:
            text = await asyncio.to_thread(_run_in_thread, run, code)
        except asyncio.CancelledError:
            run.cancelled = True  # the thread cannot be stopped; it makes no more tool calls
            raise
        except Exception as exc:
            raise ToolException(f"codemode failed: {type(exc).__name__}: {exc}") from exc
        content: list[dict[str, Any]] = [{"type": "text", "text": text}]
        dropped = len(run.images) - MAX_IMAGES
        if dropped > 0:
            content.append(
                {"type": "text", "text": f"[{dropped} earlier images left out; the last follow]"}
            )
        return content + run.images[-MAX_IMAGES:], None

    return StructuredTool(
        name=CODEMODE_TOOL_NAME,
        description=_DESCRIPTION.format(
            servers="Connected MCP servers: " + ", ".join(servers),
            functions="\n".join(_signature(name, tool) for name, tool in functions.items()),
        ),
        args_schema={
            "type": "object",
            "properties": {"code": {"type": "string", "description": "The JavaScript to run."}},
            "required": ["code"],
        },
        coroutine=codemode,
        response_format="content_and_artifact",
        handle_tool_error=True,
    )
