"""Subagents plugin: agent types, tool resolution, the task tool, the cap, timeout, background."""

import subprocess
import sys
from pathlib import Path

import pytest
from fakes import ScriptedModel, call, echo
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from src.agent.context import XAIContext
from src.agent.plugins import load_plugins
from src.agent.skills import SkillError
from src.subagents import background as bg
from src.subagents import plugin as sub_plugin
from src.subagents import runner
from src.subagents.agent_types import AgentType, parse_agent_type, scan_agent_types


def write_agent(root: Path, name: str, front: str = "", body: str = "Be brief.") -> Path:
    folder = root / name
    folder.mkdir(parents=True)
    default = f"name: {name}\ndescription: Use when testing.\ntools: [echo]\n"
    (folder / "AGENT.md").write_text(f"---\n{front or default}---\n{body}\n", encoding="utf-8")
    return folder


def agent_type(**kwargs) -> AgentType:
    values = {"name": "t", "description": "d", "prompt": "p", "tools": ("echo",)}
    return AgentType(**{**values, **kwargs})


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch the subagent model; returns a setter for the scripted model."""
    holder: dict = {}

    def use(model: ScriptedModel) -> ScriptedModel:
        holder["model"] = model
        monkeypatch.setattr(runner, "create_llm", lambda **kwargs: holder["model"])
        return model

    runner._agents.clear()
    return use


@pytest.fixture
def registry_tools(monkeypatch):
    from src.agent.tools import registry

    @tool
    def render_widget_card(x: str) -> str:
        """Render."""
        return x

    tools = [echo, sub_plugin.task, sub_plugin.task_status, render_widget_card]
    monkeypatch.setattr(registry, "TOOLS", tools)
    return tools


def test_shipped_agent_types_load():
    types = scan_agent_types()
    assert {"research", "general"} <= set(types)
    assert types["research"].max_model_calls == 25 and types["research"].model is None
    assert "search_documents" in types["research"].tools and types["general"].tools == ("*",)


def test_agent_md_validation(tmp_path):
    write_agent(tmp_path, "good", "name: good\ndescription: Use it.\ntools: [a, 'mcp_*']\n")
    write_agent(tmp_path, "wrong", "name: other\ndescription: x\n")
    write_agent(tmp_path, "nodesc", "name: nodesc\n")
    write_agent(tmp_path, "badcap", "name: badcap\ndescription: x\nmax_model_calls: 0\n")
    write_agent(tmp_path, "empty", body="")
    assert list(scan_agent_types(tmp_path)) == ["good"]
    assert parse_agent_type(tmp_path / "good").tools == ("a", "mcp_*")
    with pytest.raises(SkillError):
        parse_agent_type(tmp_path / "wrong")


def test_resolve_tools_by_name_and_glob(registry_tools):
    @tool
    def mcp_search(q: str) -> str:
        """s"""
        return q

    available = [*registry_tools, mcp_search]
    assert [t.name for t in runner.resolve_tools(["echo", "mcp_*"], available)] == [
        "echo",
        "mcp_search",
    ]
    names = [t.name for t in runner.resolve_tools(["*"], available)]
    assert names == ["echo", "mcp_search"]  # no task, task_status or widget-rendering tool
    assert runner.resolve_tools(["echo"], available, hidden=["echo"]) == []
    assert runner.resolve_tools(["missing"], available) == []


def test_task_description_holds_the_index():
    description = sub_plugin.task.description
    assert "- research:" in description and "- general:" in description


def parent_agent(*parent_calls: AIMessage):
    model = ScriptedModel(script=[*parent_calls, AIMessage(content="done")])
    return create_agent(
        model, tools=[sub_plugin.task, sub_plugin.task_status], context_schema=XAIContext
    )


async def run_parent(parent, **ctx):
    out = await parent.ainvoke(
        {"messages": [HumanMessage(content="go")]}, context=XAIContext(**ctx)
    )
    return [m for m in out["messages"] if isinstance(m, ToolMessage)]


async def test_foreground_task_returns_report_and_artifact(fake_llm, registry_tools):
    sub = fake_llm(
        ScriptedModel(script=[call("echo", {"text": "hi"}), AIMessage(content="REPORT")])
    )
    args = {"agent": "general", "instructions": "do it"}
    (msg,) = await run_parent(parent_agent(call("task", args)))
    assert msg.content == "REPORT"
    assert msg.artifact["tool_calls"] == ["echo"] and msg.artifact["model_calls"] == 2
    assert msg.artifact["agent"] == "general" and msg.artifact["instructions"] == "do it"
    assert sub.calls == 2


async def test_unknown_agent_and_empty_instructions_are_error_strings(registry_tools):
    bad = {"agent": "nope", "instructions": "x"}
    (msg,) = await run_parent(parent_agent(call("task", bad)))
    assert msg.content.startswith("ERROR: unknown agent") and "research" in msg.content
    (msg,) = await run_parent(parent_agent(call("task", {"agent": "general", "instructions": " "})))
    assert msg.content.startswith("ERROR")


async def test_subagent_tokens_stay_out_of_the_parent_stream(fake_llm, registry_tools):
    fake_llm(ScriptedModel(script=[call("echo", {"text": "hi"}), AIMessage(content="SUBTEXT")]))
    parent = parent_agent(call("task", {"agent": "general", "instructions": "x"}))
    seen = []
    async for ns, mode, _chunk in parent.astream(
        {"messages": [HumanMessage(content="go")]},
        stream_mode=["messages", "updates"],
        subgraphs=True,
        context=XAIContext(),
    ):
        seen.append((ns, mode))
    assert all(ns == () for ns, _ in seen)


async def test_model_call_cap(fake_llm):
    fake_llm(ScriptedModel(script=[call("echo", {"text": "again"})]))
    result = await runner.run_subagent(agent_type(max_model_calls=2), "x", tools=[echo])
    assert result.model_calls == 3  # two real calls plus the limit reply
    assert result.report == runner.LIMIT_REPLY


async def test_timeout_is_an_error_not_a_raise(fake_llm):
    fake_llm(ScriptedModel(script=[AIMessage(content="late")], delay_s=1.0))
    result = await runner.run_subagent(agent_type(), "x", tools=[echo], timeout_s=0.05)
    assert "timed out" in result.error


async def test_xai_guard_still_applies_in_a_subagent(fake_llm):
    ran = []

    @tool
    def get_prediction(instance: dict, model_id: str | None = None) -> str:
        """Predict."""
        ran.append(instance)
        return "ok"

    fake_llm(ScriptedModel(script=[call("get_prediction", {}), AIMessage(content="asked")]))
    result = await runner.run_subagent(
        agent_type(tools=("get_prediction",)),
        "x",
        tools=[get_prediction],
        state={"model_catalog": []},
    )
    assert ran == [] and result.report == "asked"


class FakeClient:
    """Stands in for the LangGraph SDK client."""

    def __init__(self, status="busy", values=None):
        self.created: list = []
        self.thread = {"status": status, "metadata": {"kind": "subagent"}}
        self.values = values or {}
        self.threads, self.runs = self, self

    async def create(self, *args, **kwargs):
        self.created.append((args, kwargs))
        return {"thread_id": "T1"}

    async def get(self, task_id):
        return self.thread

    async def get_state(self, task_id):
        return {"values": self.values}


async def test_background_start_and_status(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(bg, "_client", lambda: client)
    args = {"agent": "research", "instructions": "dig", "background": True}
    (msg,) = await run_parent(parent_agent(call("task", args)), thread_id="P1")
    assert "T1" in msg.content and msg.artifact["task_id"] == "T1"
    (_, thread_kwargs), (run_args, run_kwargs) = client.created
    assert thread_kwargs["metadata"]["parent_thread_id"] == "P1"
    assert run_args == ("T1", "subagent")
    assert run_kwargs["input"] == {"agent": "research", "instructions": "dig"}
    assert run_kwargs["context"]["thread_id"] == "P1"

    status = {"task_id": "T1"}
    (msg,) = await run_parent(parent_agent(call("task_status", status)))
    assert "still running" in msg.content
    client.thread["status"], client.values = "idle", {"report": "FOUND"}
    (msg,) = await run_parent(parent_agent(call("task_status", status)))
    assert msg.content == "FOUND"
    client.values = {"error": "boom"}
    (msg,) = await run_parent(parent_agent(call("task_status", status)))
    assert msg.content.startswith("ERROR") and "boom" in msg.content
    client.thread["metadata"] = {}
    (msg,) = await run_parent(parent_agent(call("task_status", status)))
    assert msg.content.startswith("ERROR")


async def test_background_graph_runs_the_agent(fake_llm, registry_tools):
    from src.subagents.graph import graph

    fake_llm(ScriptedModel(script=[AIMessage(content="BG REPORT")]))
    out = await graph.ainvoke({"agent": "general", "instructions": "go"})
    assert out["report"] == "BG REPORT" and out["error"] == ""
    out = await graph.ainvoke({"agent": "nope", "instructions": "go"})
    assert "unknown agent" in out["error"]


def test_plugin_contract_and_off_by_default():
    assert sub_plugin.PLUGIN.name == "subagents"
    assert [t.name for t in sub_plugin.PLUGIN.tools] == ["task", "task_status"]
    assert load_plugins({"subagents": ("src.subagents.plugin", False)}) == []


def test_importing_the_agent_does_not_import_subagents():
    code = (
        "import sys, os; os.environ.pop('SUBAGENTS_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry, src.agent.graph\n"
        "names = [t.name for t in src.agent.tools.registry.TOOLS]\n"
        "bad = [m for m in sys.modules if m.startswith('src.subagents')]\n"
        "sys.exit(1 if bad or 'task' in names else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)  # noqa: S603
    assert result.returncode == 0, result.stderr[-500:]
