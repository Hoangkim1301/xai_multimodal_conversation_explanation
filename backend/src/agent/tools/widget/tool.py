"""Widget tools, ``build_widget`` and ``edit_widget`` (docs/adr/0010, phase 3).

Each tool makes one internal chat-model call with a fresh context: ``rules.md``
as the system prompt, the request, and the tool results the request names, read from the thread
state. The HTML comes back as the artifact for the browser (``SandboxFrame``); the main model gets
a short text only, so the code never enters its history. Tools never raise.

Off by default (``GENUI_WIDGETS_ENABLED``): ``ENABLED`` makes ``discover_tools()`` skip this module.
"""

import contextlib
import json
import re
from pathlib import Path
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from src.agent.llm_factory import create_llm
from src.agent.message_utils import _omit_image_payloads, message_content_to_text
from src.config.runtime_config import genui_widgets_enabled

ENABLED = genui_widgets_enabled()
RULES = Path(__file__).with_name("rules.md")
"""Widget-writing rules: the system prompt of the internal model call."""
BUILD_NAME = "build_widget"
EDIT_NAME = "edit_widget"

MAX_HTML_BYTES = 200_000
MAX_SOURCE_CHARS = 12_000
"""Longest tool result (characters) sent to the writer; a longer one is cut."""

_FENCE = re.compile(r"```(?:html|svg|xml)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DOCUMENT_TAGS = re.compile(
    r"<!doctype[^>]*>|</?(?:html|head|body)\b[^>]*>|<title\b[^>]*>.*?</title>|<meta\b[^>]*>",
    re.DOTALL | re.IGNORECASE,
)
_EXTERNAL = (
    (re.compile(r"<script\b[^>]*\bsrc\s*=", re.IGNORECASE), "<script src=...>"),
    (
        re.compile(r"<link\b[^>]*\bhref\s*=\s*[\"']?(?:https?:)?//", re.IGNORECASE),
        "<link href=...>",
    ),
    (re.compile(r"@import\b", re.IGNORECASE), "@import"),
    (re.compile(r"\bfetch\s*\(", re.IGNORECASE), "fetch()"),
    (re.compile(r"\bXMLHttpRequest\b"), "XMLHttpRequest"),
    (re.compile(r"\bWebSocket\b"), "WebSocket"),
    (
        re.compile(r"<(?:img|iframe|source|video|audio)\b[^>]*\bsrc\s*=\s*[\"']?https?:", re.I),
        "an external src",
    ),
)


def clean_html(text: str) -> tuple[str, str | None]:
    """The widget fragment in a model reply and an error text (``None`` when it is acceptable).

    Takes the first code fence when there is one, drops document wrapper tags (the frame wants a
    fragment), then checks size and external resources.
    """
    text = (text or "").strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1)
    html = _DOCUMENT_TAGS.sub("", text).strip()
    if not html:
        return "", "the writer returned no HTML."
    if len(html.encode("utf-8")) > MAX_HTML_BYTES:
        return "", f"the widget is over {MAX_HTML_BYTES // 1000} KB; ask for a smaller one."
    for pattern, label in _EXTERNAL:
        if pattern.search(html):
            return "", (
                f"the widget uses {label}, but the sandbox has no network. "
                "Inline all code and data and retry."
            )
    return html, None


def tool_result_text(messages: list[BaseMessage], call_id: str) -> str | None:
    """The result of the tool call ``call_id`` as text for the writer, or ``None`` if absent.

    Image payloads (``*_b64``) are dropped and the text is capped at ``MAX_SOURCE_CHARS``.
    """
    for message in reversed(messages):
        if not isinstance(message, ToolMessage) or message.tool_call_id != call_id:
            continue
        content = message.content
        if isinstance(content, str):
            with contextlib.suppress(ValueError):
                content = json.loads(content)
        if not isinstance(content, str):
            try:
                content = json.dumps(_omit_image_payloads(content), ensure_ascii=False)
            except (TypeError, ValueError):
                content = str(content)
        if len(content) > MAX_SOURCE_CHARS:
            content = content[:MAX_SOURCE_CHARS] + " ...[cut]"
        return f"{message.name or 'tool'} ({call_id}): {content}"
    return None


def previous_widget(messages: list[BaseMessage], title: str) -> dict[str, Any] | None:
    """The latest widget artifact titled ``title`` from earlier widget tool results."""
    for message in reversed(messages):
        if not isinstance(message, ToolMessage) or message.name not in {BUILD_NAME, EDIT_NAME}:
            continue
        artifact = message.artifact
        if isinstance(artifact, dict) and artifact.get("title") == title and artifact.get("html"):
            return artifact
    return None


def _rules() -> str | None:
    try:
        return RULES.read_text(encoding="utf-8")
    except OSError:
        return None


def _write(prompt: str) -> tuple[str, str | None]:
    """One internal call (tag ``nostream``, like ``get_llm_opinion``): ``(html, error)``."""
    rules = _rules()
    if rules is None:
        return "", "the widget rules file is missing."
    try:
        llm = create_llm().with_config({"tags": ["nostream"]})
        response = llm.invoke([SystemMessage(content=rules), HumanMessage(content=prompt)])
        text = message_content_to_text(getattr(response, "content", response))
    except Exception as exc:
        return "", f"the widget writer failed: {exc}"
    return clean_html(text)


def _finish(
    title: str, html: str, before: dict[str, Any] | None, source_call_ids: list[str]
) -> tuple[str, dict[str, Any]]:
    version = int((before or {}).get("version") or 0) + 1
    artifact = {
        "title": title,
        "version": version,
        "html": html,
        "source_call_ids": source_call_ids,
    }
    size_kb = max(1, round(len(html.encode("utf-8")) / 1000))
    return (
        f'Rendered widget "{title}" (version {version}, {size_kb} KB). The user sees it.',
        artifact,
    )


def run_build_widget(
    messages: list[BaseMessage], request: str, title: str, source_call_ids: list[str]
) -> tuple[str, dict[str, Any] | None]:
    """The ``build_widget`` body: ``(text for the model, artifact for the browser)``."""
    title, request = (title or "").strip(), (request or "").strip()
    if not title or not request:
        return "ERROR: build_widget needs a title and a request.", None
    ids = [str(item).strip() for item in source_call_ids or [] if str(item).strip()]
    sources, missing = [], []
    for call_id in ids:
        text = tool_result_text(messages, call_id)
        (sources if text else missing).append(text or call_id)
    if missing:
        return f"ERROR: no tool result with these ids in the thread: {', '.join(missing)}.", None
    prompt = f"Widget title: {title}\n\nRequest:\n{request}"
    if sources:
        prompt += "\n\nData (tool results; use these values exactly):\n" + "\n\n".join(sources)
    html, error = _write(prompt)
    if error:
        return f"ERROR: {error}", None
    return _finish(title, html, previous_widget(messages, title), ids)


def run_edit_widget(
    messages: list[BaseMessage], title: str, change: str
) -> tuple[str, dict[str, Any] | None]:
    """The ``edit_widget`` body: ``(text for the model, artifact for the browser)``."""
    title, change = (title or "").strip(), (change or "").strip()
    if not title or not change:
        return "ERROR: edit_widget needs a title and a change.", None
    before = previous_widget(messages, title)
    if before is None:
        return f'ERROR: no widget titled "{title}" in this conversation. Use build_widget.', None
    prompt = (
        f"Widget title: {title}\n\nCurrent code:\n```html\n{before['html']}\n```\n\n"
        f"Change to make:\n{change}\n\nReturn the complete updated widget."
    )
    html, error = _write(prompt)
    if error:
        return f"ERROR: {error}", None
    return _finish(title, html, before, list(before.get("source_call_ids") or []))


@tool(BUILD_NAME, response_format="content_and_artifact")
def build_widget(
    request: Annotated[
        str,
        Field(description="What the widget shows and does, with the sizes, labels and options."),
    ],
    title: Annotated[
        str, Field(description="Short name of the widget; edit_widget finds it by this title.")
    ],
    runtime: ToolRuntime,
    source_call_ids: Annotated[
        list[str] | None,
        Field(
            description=(
                "tool_call_id of earlier tool results whose data the widget shows. The writer "
                "reads them itself, so do not copy numbers into the request."
            )
        ),
    ] = None,
) -> tuple[str, Any]:
    """Show an interactive visual the user can play with: a calculator, a simulation, a custom chart
    or drawing that the render_spec components cannot make. A separate writer builds the HTML in a
    sandbox, so describe what you want and name the tool results it needs in source_call_ids.
    Do not use it for tables, forms, comparisons or dashboards (use render_spec), for an answer
    that reads fine as text, or when the user asks for the code (use a code block).
    """
    messages = list((runtime.state or {}).get("messages") or [])
    return run_build_widget(messages, request, title, source_call_ids or [])


@tool(EDIT_NAME, response_format="content_and_artifact")
def edit_widget(
    title: Annotated[
        str, Field(description="Title of a widget built earlier in this conversation.")
    ],
    change: Annotated[str, Field(description="The change to make, in words.")],
    runtime: ToolRuntime,
) -> tuple[str, Any]:
    """Change a widget built earlier with build_widget: describe the change in words. The writer
    sees the current code and returns the updated widget, which replaces the old one.
    """
    messages = list((runtime.state or {}).get("messages") or [])
    return run_edit_widget(messages, title, change)
