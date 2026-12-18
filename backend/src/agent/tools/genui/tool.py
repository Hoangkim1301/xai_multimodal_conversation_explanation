"""The generative UI tool, ``render_spec`` (docs/adr/0009, 0011).

It validates a UI spec the model wrote as JSONL patches and returns the full spec as the artifact,
which the browser draws. The tool description and input schema come from ``catalog.json``, which
the frontend exports, so both sides agree. The component reference and composing rules are the
``generative-ui`` skill (``src/agent/skills/generative-ui/SKILL.md``); ``render_spec`` refuses
until the model has loaded it with ``load_skill``.

Off by default (``GENUI_ENABLED``): ``ENABLED`` makes ``discover_tools()`` skip this module's
tools. ``jsonschema`` and ``jsonpatch`` are imported inside the functions that need them, so an
off tool imports neither.
"""

from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from src.agent.skills.loader import skill_loaded
from src.agent.tools.genui.core.catalog import load_catalog
from src.config.runtime_config import genui_enabled

ENABLED = genui_enabled()
SKILL_NAME = "generative-ui"

_CATALOG = load_catalog()
TOOL_NAME: str = _CATALOG["tool"]["name"]
_PROPS = _CATALOG["tool"]["input_schema"]["properties"]

SKILL_NOT_LOADED = (
    f'ERROR: load the "{SKILL_NAME}" skill first: call load_skill with name "{SKILL_NAME}", '
    f"read it, then call {TOOL_NAME} again."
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
    from src.agent.tools.genui.core.spec import build_spec, spec_is_too_large
    from src.agent.tools.genui.core.validate import format_issues, validate_spec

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
    if not skill_loaded(messages, SKILL_NAME):
        return SKILL_NOT_LOADED, None
    return run_render_spec(messages, title, patches, spec)
