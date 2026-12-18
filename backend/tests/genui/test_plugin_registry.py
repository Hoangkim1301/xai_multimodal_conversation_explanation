"""The generative UI plugin is off by default, never imported when off, and its tools match the
catalog the frontend exports (docs/adr/0009)."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import middleware as mw
from src.agent.plugins import load_plugins
from src.config.runtime_config import genui_enabled
from src.config.settings import Settings, settings
from src.genui import plugin as genui
from src.genui.core.catalog import load_catalog


def test_genui_is_off_by_default():
    assert Settings(_env_file=None).genui_enabled is False


def test_genui_enabled_reads_the_setting(monkeypatch):
    monkeypatch.setattr(settings, "genui_enabled", True)
    assert genui_enabled() is True
    monkeypatch.setattr(settings, "genui_enabled", False)
    assert genui_enabled() is False


def test_importing_the_agent_does_not_import_genui():
    code = (
        "import sys, os; os.environ.pop('GENUI_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry, src.agent.graph\n"
        "bad = [m for m in sys.modules if m == 'src.genui' or m.startswith('src.genui.')]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


def test_the_plugin_loads_and_offers_both_tools():
    loaded = load_plugins({"genui": ("src.genui.plugin", True)})
    assert [p.name for p in loaded] == ["genui"]
    assert [t.name for t in loaded[0].tools] == ["read_ui_guide", "render_spec"]
    assert "ToolResult" in loaded[0].skill


def test_the_guard_exempts_the_genui_tool_names():
    assert {genui.TOOL_NAME, genui.GUIDE_TOOL_NAME} <= mw.UNGUARDED_TOOLS


def test_the_tool_schema_matches_the_exported_input_schema():
    exported = load_catalog()["tool"]["input_schema"]
    schema = genui.render_spec.tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == set(exported["properties"])
    assert set(schema.get("required", [])) == set(exported.get("required", []))
    assert "runtime" not in schema["properties"]
    assert genui.render_spec.description == load_catalog()["tool"]["description"]


def test_the_guide_tool_returns_the_exported_guide():
    assert genui.read_ui_guide.invoke({}) == load_catalog()["guide"]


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


def test_the_tool_reads_the_thread_messages_when_run_by_a_tool_node():
    """ToolNode injects the runtime, so a second call patches the first call's artifact."""
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([genui.read_ui_guide, genui.render_spec]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()

    def call(call_id: str, args: dict) -> AIMessage:
        return AIMessage(
            content="", tool_calls=[{"name": "render_spec", "args": args, "id": call_id}]
        )

    first = call("1", {"title": "t", "patches": PATCHES})
    done = graph.invoke({"messages": [HumanMessage(content="x"), first]})["messages"][-1]
    assert done.artifact["version"] == 1 and done.status == "success"
    patch = '{"op":"replace","path":"/elements/c/props/title","value":"B"}'
    second = call("2", {"title": "t", "patches": patch})
    out = graph.invoke({"messages": [HumanMessage(content="x"), first, done, second]})
    assert out["messages"][-1].artifact["spec"]["elements"]["c"]["props"] == {"title": "B"}


def test_errors_reach_the_model_text_and_the_spec_is_still_returned():
    bad = '{"op":"add","path":"/root","value":"x"}'
    text, artifact = genui.run_render_spec([], "t", bad, None)
    assert "has errors" in text and 'Root "x"' in text
    assert artifact is not None and artifact["issues"][0]["code"] == "unknown-root"


def test_missing_input_is_an_error_string_not_an_exception():
    assert genui.run_render_spec([], "t", "", None)[1] is None
    assert genui.run_render_spec([], "  ", PATCHES, None)[0].startswith("ERROR")
