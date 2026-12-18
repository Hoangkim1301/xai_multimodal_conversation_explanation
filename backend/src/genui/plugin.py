"""Generative UI plugin entry (``PLUGIN``). The agent registry imports this only when
GENUI_ENABLED (docs/adr/0009).

Two tools. ``read_ui_guide`` returns the component reference and composing rules once per
conversation (it is long, so it is a tool and not part of every prompt). ``render_spec``
validates a UI spec the model wrote as JSONL patches and returns the full spec as the artifact,
which the browser draws. The tool description and input schema come from ``catalog.json``, which
the frontend exports, so both sides agree.
"""

from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from src.agent.plugins import Plugin, PluginUnavailable
from src.genui.core.catalog import CatalogMissing, load_catalog
from src.genui.core.spec import build_spec, spec_is_too_large
from src.genui.core.validate import format_issues, validate_spec

_CATALOG = load_catalog()
TOOL_NAME: str = _CATALOG["tool"]["name"]
GUIDE_TOOL_NAME: str = _CATALOG["guide_tool"]["name"]
_PROPS = _CATALOG["tool"]["input_schema"]["properties"]

SKILL = (
    "Generative UI: besides Markdown and the XAI tool cards you can show an interface built from "
    f"the app's components. Call {GUIDE_TOOL_NAME} once in a conversation before your first "
    f"{TOOL_NAME}. Use Markdown for an answer read once, and {TOOL_NAME} for structured content "
    "the user scans or acts on: comparisons, forms, dashboards, step lists, or an explanation "
    "arranged around tool results. Show what an XAI tool returned with a ToolResult element, "
    "never retype its numbers. Add a short sentence of text next to the interface."
)


def previous_spec(messages: list[BaseMessage], title: str) -> tuple[dict[str, Any] | None, int]:
    """The latest spec of ``title`` and its version, read from earlier ``render_spec`` results."""
    for message in reversed(messages):
        if not isinstance(message, ToolMessage) or message.name != TOOL_NAME:
            continue
        artifact = message.artifact
        if isinstance(artifact, dict) and artifact.get("title") == title:
            return artifact.get("spec"), int(artifact.get("version") or 0)
    return None, 0


def run_render_spec(
    messages: list[BaseMessage], title: str, patches: str, spec: dict[str, Any] | None
) -> tuple[str, dict[str, Any] | None]:
    """The tool body: ``(text for the model, artifact for the browser)``. Never raises."""
    title = (title or "").strip()
    if not title:
        return "ERROR: render_spec needs a title.", None
    if not patches and not isinstance(spec, dict):
        return "ERROR: pass `patches` (JSONL) or a complete `spec`.", None
    before, version = previous_spec(messages, title)
    built, issues = build_spec(before, patches or "", spec)
    if spec_is_too_large(built):
        return "ERROR: the spec is too large; build a smaller one.", None
    issues = issues + validate_spec(built)
    version += 1
    artifact = {"title": title, "version": version, "spec": built, "issues": issues}
    count = len(built.get("elements", {}))
    text = f'Rendered "{title}" (version {version}, {count} elements).'
    feedback = format_issues(issues)
    if any(issue["severity"] == "error" for issue in issues):
        text += f" It has errors, so fix them with small patches on the same title.\n{feedback}"
    elif feedback:
        text += f"\n{feedback}"
    return text, artifact


@tool(
    TOOL_NAME, description=_CATALOG["tool"]["description"], response_format="content_and_artifact"
)
def render_spec(
    title: Annotated[str, Field(description=_PROPS["title"]["description"])],
    runtime: ToolRuntime,
    patches: Annotated[str, Field(description=_PROPS["patches"]["description"])] = "",
    spec: Annotated[dict | None, Field(description=_PROPS["spec"]["description"])] = None,
) -> tuple[str, Any]:
    messages = list((runtime.state or {}).get("messages") or [])
    return run_render_spec(messages, title, patches, spec)


@tool(
    GUIDE_TOOL_NAME,
    description=(
        f"Returns the component reference, the patch format and the composing rules for "
        f"{TOOL_NAME}. "
        f"Call it once per conversation, before the first {TOOL_NAME}, and not again."
    ),
)
def read_ui_guide() -> str:
    return _CATALOG["guide"]


def _startup_check() -> None:
    try:
        load_catalog()
    except CatalogMissing as exc:
        raise PluginUnavailable(str(exc)) from exc


PLUGIN = Plugin(
    name="genui",
    tools=[read_ui_guide, render_spec],
    skill=SKILL,
    startup_check=_startup_check,
)
