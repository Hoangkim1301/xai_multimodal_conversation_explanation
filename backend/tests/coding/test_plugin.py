"""The bash tool: per-thread folders, one command at a time per thread, startup checks."""

import json
import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from src.agent.context import XAIContext
from src.agent.plugins import PluginUnavailable
from src.coding import plugin
from src.coding.execution import ExecResult
from src.config.settings import settings


class FakeBackend:
    def __init__(self, result: ExecResult | None = None, delay: float = 0.0):
        self.calls: list[tuple[str, Path, float]] = []
        self.result = result or ExecResult(0, "ok\n")
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def run(self, command, cwd, timeout_s):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        self.calls.append((command, cwd, timeout_s))
        with self._lock:
            self.active -= 1
        return self.result


@pytest.fixture
def backend(tmp_path):
    fake = FakeBackend()
    plugin.set_backend(fake, tmp_path)
    yield fake
    plugin.set_backend(None, None)


def test_run_returns_the_json_result_in_the_threads_folder(backend, tmp_path):
    out = json.loads(plugin.run_bash("ls", "thread-1"))
    assert out == {"returncode": 0, "output": "ok\n", "exception_info": ""}
    command, cwd, timeout = backend.calls[0]
    assert command == "ls"
    assert cwd == tmp_path / "thread-1" and cwd.is_dir()
    assert timeout == settings.coding_command_timeout_s


def test_threads_get_separate_folders(backend, tmp_path):
    plugin.run_bash("a", "t1")
    plugin.run_bash("b", "t2")
    assert {call[1].name for call in backend.calls} == {"t1", "t2"}


@pytest.mark.parametrize("bad", ["../escape", "a/b", "..", "x\\y", "C:\\evil", ""])
def test_unsafe_thread_ids_cannot_leave_the_workspace(backend, tmp_path, bad):
    plugin.run_bash("pwd", bad)
    cwd = backend.calls[0][1]
    assert cwd.parent == tmp_path
    assert cwd.resolve().is_relative_to(tmp_path.resolve())


def test_no_thread_id_uses_a_shared_default_folder(backend, tmp_path):
    plugin.run_bash("pwd", None)
    assert backend.calls[0][1] == tmp_path / "no-thread"


def test_commands_of_one_thread_never_overlap(tmp_path):
    fake = FakeBackend(delay=0.05)
    plugin.set_backend(fake, tmp_path)
    try:
        threads = [threading.Thread(target=plugin.run_bash, args=("x", "same")) for _ in range(4)]
        for item in threads:
            item.start()
        for item in threads:
            item.join()
        assert len(fake.calls) == 4
        assert fake.max_active == 1
    finally:
        plugin.set_backend(None, None)


def test_different_threads_may_run_together(tmp_path):
    fake = FakeBackend(delay=0.2)
    plugin.set_backend(fake, tmp_path)
    try:
        threads = [threading.Thread(target=plugin.run_bash, args=("x", f"t{i}")) for i in range(3)]
        for item in threads:
            item.start()
        for item in threads:
            item.join()
        assert fake.max_active > 1
    finally:
        plugin.set_backend(None, None)


def test_an_empty_command_is_a_result_not_a_run(backend):
    out = json.loads(plugin.run_bash("   ", "t"))
    assert out["returncode"] == -1 and "empty" in out["exception_info"]
    assert backend.calls == []


def test_a_backend_exception_becomes_a_result(tmp_path):
    class Broken:
        def run(self, command, cwd, timeout_s):
            raise RuntimeError("boom")

    plugin.set_backend(Broken(), tmp_path)
    try:
        out = json.loads(plugin.run_bash("ls", "t"))
        assert "RuntimeError: boom" in out["exception_info"]
    finally:
        plugin.set_backend(None, None)


def test_not_ready_is_a_result_not_a_crash():
    plugin.set_backend(None, None)
    out = json.loads(plugin.run_bash("ls", "t"))
    assert "not ready" in out["exception_info"]


def test_the_model_sees_only_the_command_argument():
    schema = plugin.bash.tool_call_schema.model_json_schema()
    assert plugin.bash.name == "bash" == plugin.TOOL_NAME
    assert set(schema["properties"]) == {"command"}
    assert schema["required"] == ["command"]
    assert "fresh" not in plugin.bash.description  # wording is free; the facts are not
    assert "new shell" in plugin.bash.description
    assert f"{settings.coding_command_timeout_s:g} seconds" in plugin.bash.description


def test_the_tool_gets_the_thread_id_from_the_run_context(backend, tmp_path):
    # ToolNode injects the runtime only inside a graph run, so run a one-node graph.
    graph = StateGraph(MessagesState, context_schema=XAIContext)
    graph.add_node("tools", ToolNode([plugin.bash]))
    graph.add_edge(START, "tools")
    app = graph.compile()
    message = AIMessage(
        content="",
        tool_calls=[
            {"id": "c1", "name": "bash", "args": {"command": "echo hi"}, "type": "tool_call"}
        ],
    )

    result = app.invoke({"messages": [message]}, context=XAIContext(thread_id="chat-42"))

    assert json.loads(result["messages"][-1].content)["returncode"] == 0
    assert backend.calls[0][0] == "echo hi"
    assert backend.calls[0][1] == tmp_path / "chat-42"


@pytest.fixture
def clean_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "coding_shell", "")
    yield
    plugin.set_backend(None, None)


def test_startup_needs_a_workspace(monkeypatch, clean_settings):
    monkeypatch.setattr(settings, "coding_workspace", "")
    with pytest.raises(PluginUnavailable, match="CODING_WORKSPACE is not set"):
        plugin._startup_check()


def test_startup_needs_an_absolute_workspace(monkeypatch, clean_settings):
    monkeypatch.setattr(settings, "coding_workspace", "relative/dir")
    with pytest.raises(PluginUnavailable, match="absolute"):
        plugin._startup_check()


@pytest.mark.parametrize("where", ["uploads", "uploads/inner", "."])
def test_workspace_must_not_overlap_the_upload_store(monkeypatch, clean_settings, tmp_path, where):
    monkeypatch.setattr(settings, "coding_workspace", str(tmp_path / where))
    with pytest.raises(PluginUnavailable, match="UPLOAD_DIR"):
        plugin._startup_check()


def test_startup_without_bash_is_unavailable(monkeypatch, clean_settings, tmp_path):
    monkeypatch.setattr(settings, "coding_workspace", str(tmp_path / "work"))
    monkeypatch.setattr(settings, "coding_shell", str(tmp_path / "missing-bash"))
    with pytest.raises(PluginUnavailable, match="CODING_SHELL"):
        plugin._startup_check()


def test_startup_creates_the_workspace_and_sets_a_local_backend(
    monkeypatch, clean_settings, tmp_path
):
    shell = tmp_path / "bash"
    shell.write_text("")
    work = tmp_path / "work"
    monkeypatch.setattr(settings, "coding_workspace", str(work))
    monkeypatch.setattr(settings, "coding_shell", str(shell))
    plugin._startup_check()
    assert work.is_dir()
    assert plugin._backend.shell == str(shell)
    assert plugin._workspace == work.resolve()
