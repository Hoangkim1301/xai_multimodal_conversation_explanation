"""``build_widget`` and ``edit_widget``: one internal model call, checked HTML as the artifact
(docs/adr/0010 phase 3). The model is always a stub; no live LLM."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import json
import subprocess
import sys

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.agent import middleware as mw
from src.agent.tools.widget import tool as widget
from src.config.runtime_config import genui_widgets_enabled
from src.config.settings import Settings, settings

HTML = "<style>p{color:var(--color-text)}</style><h2 class='sr-only'>t</h2><p>hi</p>"


class StubLLM:
    """Records the messages it is invoked with and answers a fixed text."""

    def __init__(self, reply: str):
        self.reply = reply
        self.calls: list[list] = []
        self.config: dict = {}

    def with_config(self, config):
        self.config = config
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.reply)


@pytest.fixture
def llm(monkeypatch):
    stub = StubLLM(f"```html\n{HTML}\n```")
    monkeypatch.setattr(widget, "create_llm", lambda: stub)
    return stub


def result(call_id: str, name: str, content, artifact=None) -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id=call_id, artifact=artifact)


def test_widgets_are_off_by_default_and_the_setting_is_read(monkeypatch):
    assert Settings(_env_file=None).genui_widgets_enabled is False
    monkeypatch.setattr(settings, "genui_widgets_enabled", True)
    assert genui_widgets_enabled() is True


def test_the_guard_exempts_both_tools():
    assert {"build_widget", "edit_widget"} <= mw.UNGUARDED_TOOLS


def _registry_names(**env: str) -> list[str]:
    code = (
        "import os\n"
        + "".join(f"os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
        + "from src.agent.tools.registry import TOOLS\n"
        "print('NAMES:' + ','.join(t.name for t in TOOLS))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-500:]
    line = next(x for x in out.stdout.splitlines() if x.startswith("NAMES:"))
    return line[6:].split(",")


def test_the_tools_are_registered_only_when_enabled():
    on = _registry_names(GENUI_WIDGETS_ENABLED="true")
    assert "build_widget" in on and "edit_widget" in on
    off = _registry_names(GENUI_WIDGETS_ENABLED="false")
    assert "build_widget" not in off and "edit_widget" not in off


def test_the_rules_file_is_the_system_prompt():
    assert "self-contained HTML fragment" in widget.RULES.read_text(encoding="utf-8")


def test_fences_and_document_wrappers_are_stripped():
    html, error = widget.clean_html(
        "Here:\n```html\n<!DOCTYPE html><html><body><p>x</p></body></html>\n```"
    )
    assert (html, error) == ("<p>x</p>", None)
    assert widget.clean_html("<svg viewBox='0 0 1 1'></svg>") == (
        "<svg viewBox='0 0 1 1'></svg>",
        None,
    )


@pytest.mark.parametrize(
    "code",
    [
        '<script src="https://cdn.example/x.js"></script>',
        '<link rel="stylesheet" href="https://x/y.css">',
        "<style>@import url(https://x/y.css);</style>",
        "<script>fetch('/a')</script>",
        "<script>new XMLHttpRequest()</script>",
        "<script>new WebSocket('wss://x')</script>",
        '<img src="https://x/y.png">',
    ],
)
def test_external_resources_are_rejected_with_a_reason(code):
    html, error = widget.clean_html(code)
    assert html == "" and "no network" in error


def test_empty_and_oversized_html_are_rejected():
    assert widget.clean_html("   ")[1] == "the writer returned no HTML."
    html, error = widget.clean_html("<p>" + "x" * widget.MAX_HTML_BYTES + "</p>")
    assert html == "" and "KB" in error


def test_build_returns_short_text_and_the_html_as_the_artifact(llm):
    text, artifact = widget.run_build_widget([], "a counter", "Counter", [])
    assert artifact == {"title": "Counter", "version": 1, "html": HTML, "source_call_ids": []}
    assert text.startswith('Rendered widget "Counter" (version 1,') and "<p>" not in text
    assert llm.config == {"tags": ["nostream"]}
    system, human = llm.calls[0]
    assert "self-contained HTML fragment" in system.content  # rules.md
    assert "a counter" in human.content


def test_source_results_are_read_by_call_id_without_image_payloads(llm):
    payload = {"values": [1, 2, 3], "heatmap_b64": "AAAA" * 100}
    messages = [
        HumanMessage(content="go"),
        result("c1", "get_local_explanation", json.dumps(payload)),
        result("c2", "get_prediction", "x" * (widget.MAX_SOURCE_CHARS + 500)),
        result("c3", "other", "not used"),
    ]
    _, artifact = widget.run_build_widget(messages, "bars", "Bars", ["c1", "c2"])
    prompt = llm.calls[0][1].content
    assert '"values": [1, 2, 3]' in prompt and "AAAA" not in prompt
    assert "image omitted" in prompt
    assert "[cut]" in prompt and "not used" not in prompt
    assert artifact["source_call_ids"] == ["c1", "c2"]


def test_an_unknown_source_id_is_an_error_and_no_model_call(llm):
    text, artifact = widget.run_build_widget([], "bars", "Bars", ["nope"])
    assert artifact is None and "nope" in text and text.startswith("ERROR")
    assert llm.calls == []


def test_blank_title_or_request_is_an_error(llm):
    assert widget.run_build_widget([], "", "T", [])[1] is None
    assert widget.run_build_widget([], "r", " ", [])[1] is None
    assert widget.run_edit_widget([], "T", "")[1] is None


def test_a_rejected_widget_and_a_failing_model_return_error_strings(monkeypatch, llm):
    llm.reply = '<script src="https://x/y.js"></script>'
    text, artifact = widget.run_build_widget([], "r", "T", [])
    assert artifact is None and text.startswith("ERROR") and "no network" in text

    class Boom:
        def with_config(self, config):
            return self

        def invoke(self, messages):
            raise RuntimeError("down")

    monkeypatch.setattr(widget, "create_llm", lambda: Boom())
    text, artifact = widget.run_build_widget([], "r", "T", [])
    assert artifact is None and "down" in text


def test_edit_sends_the_previous_html_and_bumps_the_version(llm):
    old = {"title": "Counter", "version": 2, "html": "<p>old</p>", "source_call_ids": ["c1"]}
    history = [
        result("a", "build_widget", "ok", {**old, "version": 1, "html": "<p>v1</p>"}),
        result("b", "edit_widget", "ok", old),
    ]
    text, artifact = widget.run_edit_widget(history, "Counter", "make it blue")
    assert artifact["version"] == 3 and artifact["html"] == HTML
    assert artifact["source_call_ids"] == ["c1"]
    prompt = llm.calls[0][1].content
    assert "<p>old</p>" in prompt and "<p>v1</p>" not in prompt and "make it blue" in prompt
    assert "version 3" in text


def test_edit_of_an_unknown_title_is_an_error(llm):
    history = [result("a", "build_widget", "ok", {"title": "A", "version": 1, "html": "<p/>"})]
    text, artifact = widget.run_edit_widget(history, "B", "change")
    assert artifact is None and 'no widget titled "B"' in text and llm.calls == []


def test_rebuilding_a_title_bumps_its_version(llm):
    history = [result("a", "build_widget", "ok", {"title": "A", "version": 4, "html": "<p/>"})]
    assert widget.run_build_widget(history, "again", "A", [])[1]["version"] == 5


def test_the_tool_schemas_hide_the_runtime():
    build = widget.build_widget.tool_call_schema.model_json_schema()
    assert set(build["properties"]) == {"request", "title", "source_call_ids"}
    assert set(build["required"]) == {"request", "title"}
    edit = widget.edit_widget.tool_call_schema.model_json_schema()
    assert set(edit["properties"]) == {"title", "change"}
    assert "render_spec" in widget.build_widget.description


def test_the_tools_work_through_a_tool_node(llm):
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([widget.build_widget, widget.edit_widget]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    call = AIMessage(
        content="",
        tool_calls=[{"name": "build_widget", "args": {"request": "r", "title": "T"}, "id": "1"}],
    )
    out = graph.invoke({"messages": [HumanMessage(content="x"), call]})["messages"][-1]
    assert out.status == "success" and out.artifact["html"] == HTML
    assert HTML not in out.content
