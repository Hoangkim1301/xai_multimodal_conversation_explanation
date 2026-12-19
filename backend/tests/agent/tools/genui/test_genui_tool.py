"""``render_spec`` is an ordinary discovered tool: off by default, found only when
GENUI_ENABLED, gated on the generative-ui skill, and it matches the catalog the frontend exports
(docs/adr/0009, 0011)."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.agent import middleware as mw
from src.agent.tools.genui import tool as genui
from src.agent.tools.genui.core.catalog import load_catalog
from src.config.runtime_config import genui_enabled
from src.config.settings import Settings, settings


def test_genui_is_off_by_default():
    assert Settings(_env_file=None).genui_enabled is False


def test_genui_enabled_reads_the_setting(monkeypatch):
    monkeypatch.setattr(settings, "genui_enabled", True)
    assert genui_enabled() is True
    monkeypatch.setattr(settings, "genui_enabled", False)
    assert genui_enabled() is False


def _registry_tool_names(enabled: bool) -> tuple[list[str], str]:
    code = (
        "import os, sys\n"
        f"os.environ['GENUI_ENABLED'] = {'true' if enabled else 'false'!r}\n"
        "from src.agent.tools.registry import TOOLS\n"
        "print('NAMES:' + ','.join(t.name for t in TOOLS))\n"
        "heavy = [m for m in sys.modules if m.startswith('src.agent.tools.genui.core.')]\n"
        "print('HEAVY:' + ','.join(heavy))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
    lines = {
        line.split(":", 1)[0]: line.split(":", 1)[1]
        for line in result.stdout.splitlines()
        if line[:6] in ("NAMES:", "HEAVY:")
    }
    return lines["NAMES"].split(","), lines["HEAVY"]


def test_the_tool_and_the_skill_loader_are_registered_when_enabled():
    names, _ = _registry_tool_names(True)
    assert "render_spec" in names and "load_skill" in names


def test_neither_is_registered_when_disabled_and_the_core_is_not_imported():
    # Other packages import jsonpatch themselves, so check our modules that import it.
    names, heavy = _registry_tool_names(False)
    assert "render_spec" not in names and "load_skill" not in names
    assert ".spec" not in heavy and ".validate" not in heavy


def test_the_guard_exempts_the_tool_name():
    assert genui.TOOL_NAME in mw.UNGUARDED_TOOLS


def test_the_tool_schema_matches_the_exported_input_schema():
    exported = load_catalog()["tool"]["input_schema"]
    schema = genui.render_spec.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == set(exported["properties"])
    assert set(schema.get("required", [])) == set(exported.get("required", []))
    assert "runtime" not in schema["properties"]
    assert genui.render_spec.description == load_catalog()["tool"]["description"]
    assert "load_skill" in genui.render_spec.description


PATCHES = "\n".join(
    [
        '{"op":"add","path":"/root","value":"c"}',
        '{"op":"add","path":"/elements/c","value":{"type":"Card","props":{"title":"Hi"}}}',
    ]
)


def test_render_spec_returns_the_spec_as_the_artifact():
    text, artifact = genui.run_render_spec([], "overview", PATCHES, None)
    assert artifact["title"] == "overview" and artifact["version"] == 1
    assert artifact["spec"]["root"] == "c" and artifact["issues"] == []
    assert text == 'Rendered "overview" (version 1, 1 elements).'


def test_a_second_call_patches_the_earlier_spec_of_the_same_title():
    _, first = genui.run_render_spec([], "overview", PATCHES, None)
    history = [
        HumanMessage(content="show"),
        AIMessage(content="", tool_calls=[{"name": "render_spec", "args": {}, "id": "1"}]),
        ToolMessage(content="ok", name="render_spec", tool_call_id="1", artifact=first),
    ]
    patch = '{"op":"replace","path":"/elements/c/props/title","value":"Bye"}'
    _, second = genui.run_render_spec(history, "overview", patch, None)
    assert second["version"] == 2
    assert second["spec"]["elements"]["c"]["props"]["title"] == "Bye"
    # Another title starts from nothing.
    _, other = genui.run_render_spec(history, "other", PATCHES, None)
    assert other["version"] == 1


def _tool_node_graph():
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([genui.render_spec]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    return builder.compile()


def _call(name: str, call_id: str, args: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


LOAD = _call("load_skill", "0", {"name": "generative-ui"})
LOADED = ToolMessage(
    content='Skill "generative-ui" loaded (folder: x).\n\nbody', name="load_skill", tool_call_id="0"
)


def test_render_spec_refuses_until_the_skill_is_loaded():
    graph = _tool_node_graph()
    first = _call("render_spec", "1", {"title": "t", "patches": PATCHES})
    out = graph.invoke({"messages": [HumanMessage(content="x"), first]})["messages"][-1]
    assert out.content == genui.SKILL_NOT_LOADED and out.artifact is None
    assert "load_skill" in out.content and "generative-ui" in out.content


def test_render_spec_runs_after_load_skill_and_patches_its_own_earlier_spec():
    """ToolNode injects the runtime, so a second call patches the first call's artifact."""
    graph = _tool_node_graph()
    first = _call("render_spec", "1", {"title": "t", "patches": PATCHES})
    history = [HumanMessage(content="x"), LOAD, LOADED, first]
    done = graph.invoke({"messages": history})["messages"][-1]
    assert done.artifact["version"] == 1 and done.status == "success"
    patch = '{"op":"replace","path":"/elements/c/props/title","value":"B"}'
    second = _call("render_spec", "2", {"title": "t", "patches": patch})
    out = graph.invoke({"messages": [*history, done, second]})
    assert out["messages"][-1].artifact["spec"]["elements"]["c"]["props"] == {"title": "B"}


def test_the_call_alone_also_counts_as_loaded():
    graph = _tool_node_graph()
    first = _call("render_spec", "1", {"title": "t", "patches": PATCHES})
    out = graph.invoke({"messages": [HumanMessage(content="x"), LOAD, first]})["messages"][-1]
    assert out.artifact["version"] == 1


def test_loading_another_skill_does_not_count():
    graph = _tool_node_graph()
    other = _call("load_skill", "0", {"name": "something-else"})
    first = _call("render_spec", "1", {"title": "t", "patches": PATCHES})
    out = graph.invoke({"messages": [HumanMessage(content="x"), other, first]})["messages"][-1]
    assert out.content == genui.SKILL_NOT_LOADED


def test_errors_reach_the_model_text_and_the_spec_is_still_returned():
    bad = '{"op":"add","path":"/root","value":"x"}'
    text, artifact = genui.run_render_spec([], "t", bad, None)
    assert "has errors" in text and 'Root "x"' in text
    assert artifact is not None and artifact["issues"][0]["code"] == "unknown-root"


def test_missing_input_is_an_error_string_not_an_exception():
    assert genui.run_render_spec([], "t", "", None)[1] is None
    assert genui.run_render_spec([], "  ", PATCHES, None)[0].startswith("ERROR")
