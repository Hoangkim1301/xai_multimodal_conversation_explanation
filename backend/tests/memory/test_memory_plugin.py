"""The memory tool: commands through the plugin, path safety, caps, scopes, startup check."""

# ruff: noqa: S603 - test-only subprocess call running this interpreter on a fixed snippet

import subprocess
import sys

import pytest
from src.agent import middleware as mw
from src.agent.plugins import PluginUnavailable, load_plugins
from src.config.runtime_config import memory_enabled
from src.config.settings import Settings, settings
from src.memory import plugin


@pytest.fixture
def mem(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "memory_dir", str(tmp_path / "mem"))
    monkeypatch.setattr(settings, "memory_scope", "global")

    def run(command: str, thread_id: str | None = "t1", **fields) -> str:
        given = {k: v for k, v in fields.items() if v is not None}
        return plugin.run_memory(thread_id, {"command": command, **given})

    return run


def test_create_view_and_directory_listing(mem):
    assert mem("create", path="/memories/a.md", file_text="one\ntwo") == (
        "File created successfully at: /memories/a.md"
    )
    assert mem("view", path="/memories/a.md") == (
        "Here's the content of /memories/a.md with line numbers:\n     1\tone\n     2\ttwo"
    )
    assert mem("view", view_range=[2, -1], path="/memories/a.md").endswith("     2\ttwo")
    listing = mem("view", path="/memories")
    assert "up to 2 levels deep in /memories" in listing
    assert "/memories/a.md" in listing


def test_edit_commands(mem):
    mem("create", path="/memories/a.md", file_text="blue\nred")
    assert mem("str_replace", path="/memories/a.md", old_str="blue", new_str="green").startswith(
        "The memory file has been edited."
    )
    assert mem("insert", path="/memories/a.md", insert_line=0, insert_text="top") == (
        "The file /memories/a.md has been edited."
    )
    assert mem("rename", old_path="/memories/a.md", new_path="/memories/b.md") == (
        "Successfully renamed /memories/a.md to /memories/b.md"
    )
    assert "top\n     2\tgreen" in mem("view", path="/memories/b.md")
    assert mem("delete", path="/memories/b.md") == "Successfully deleted /memories/b.md"


def test_error_strings(mem):
    mem("create", path="/memories/a.md", file_text="x\nx")
    assert mem("view", path="/memories/no.md") == (
        "The path /memories/no.md does not exist. Please provide a valid path."
    )
    assert mem("str_replace", path="/memories/a.md", old_str="zz", new_str="q") == (
        "No replacement was performed, old_str `zz` did not appear verbatim in /memories/a.md."
    )
    assert "Multiple occurrences of old_str `x` in lines: 1, 2" in mem(
        "str_replace", path="/memories/a.md", old_str="x", new_str="q"
    )
    assert "Invalid `insert_line` parameter: 9" in mem(
        "insert", path="/memories/a.md", insert_line=9, insert_text="z"
    )
    assert mem("delete", path="/memories/no.md") == "The path /memories/no.md does not exist"
    assert mem("create", path="/memories/a.md", file_text="again")  # refused, not raised


@pytest.mark.parametrize(
    "path",
    [
        "/memories/../x",
        "/etc/passwd",
        "memories/a.md",
        "/memories/..\\x",
        "..\\x",
        "/memories/a/../../x",
    ],
)
def test_traversal_is_refused_and_writes_nothing(mem, tmp_path, path):
    for command, fields in [
        ("view", {"path": path}),
        ("create", {"path": path, "file_text": "pwn"}),
        ("delete", {"path": path}),
        ("rename", {"old_path": path, "new_path": "/memories/n.md"}),
        ("rename", {"old_path": "/memories", "new_path": path}),
    ]:
        out = mem(command, **fields)
        assert isinstance(out, str) and "successfully" not in out.lower(), (command, path, out)
    assert not (tmp_path / "x").exists()
    assert not (tmp_path / "mem" / "x").exists()


def test_url_encoded_dots_are_a_plain_name_inside_the_root(mem, tmp_path):
    mem("create", path="/memories/%2e%2e/x", file_text="y")
    assert not (tmp_path / "mem" / "x").exists()
    assert (tmp_path / "mem" / "global" / "memories" / "%2e%2e" / "x").exists()


def test_the_root_cannot_be_deleted_or_renamed(mem, tmp_path):
    mem("create", path="/memories/a.md", file_text="x")
    for path in ("/memories", "/memories/"):
        assert "Successfully" not in mem("delete", path=path)
    assert "Successfully" not in mem("rename", old_path="/memories", new_path="/memories/z")
    assert (tmp_path / "mem" / "global" / "memories" / "a.md").exists()


def test_write_cap_and_view_truncation(mem, monkeypatch):
    monkeypatch.setattr(settings, "memory_max_file_chars", 10)
    monkeypatch.setattr(settings, "memory_max_view_chars", 60)
    assert "over the limit of 10" in mem("create", path="/memories/a.md", file_text="x" * 11)
    mem("create", path="/memories/a.md", file_text="\n".join(["line"] * 2))
    monkeypatch.setattr(settings, "memory_max_file_chars", 1000)
    mem("create", path="/memories/b.md", file_text="\n".join(["line"] * 40))
    out = mem("view", path="/memories/b.md")
    assert "Truncated at 60 characters. Use `view_range`." in out
    assert len(out) < 140


def test_global_scope_is_shared_and_thread_scope_is_separate(mem, monkeypatch, tmp_path):
    mem("create", thread_id="t1", path="/memories/g.md", file_text="shared")
    assert "shared" in mem("view", thread_id="t2", path="/memories/g.md")
    monkeypatch.setattr(settings, "memory_scope", "thread")
    mem("create", thread_id="t1", path="/memories/p.md", file_text="mine")
    assert "does not exist" in mem("view", thread_id="t2", path="/memories/p.md")
    assert (tmp_path / "mem" / "threads" / "t1" / "memories" / "p.md").exists()


def test_odd_thread_ids_cannot_leave_the_folder():
    assert plugin.thread_folder("../../etc").startswith("t-")
    assert plugin.thread_folder(None) == "no-thread"
    assert plugin.thread_folder("abc-123") == "abc-123"


def test_not_ready_without_a_dir(monkeypatch):
    monkeypatch.setattr(settings, "memory_dir", "")
    out = plugin.run_memory("t", {"command": "view", "path": "/memories"})
    assert out == "Error: The memory tool is not ready on this server."


def test_startup_check(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "memory_dir", "")
    with pytest.raises(PluginUnavailable, match="MEMORY_DIR is not set"):
        plugin._startup_check()
    monkeypatch.setattr(settings, "memory_dir", "relative/dir")
    with pytest.raises(PluginUnavailable, match="absolute"):
        plugin._startup_check()
    monkeypatch.setattr(settings, "memory_dir", str(tmp_path / "m"))
    monkeypatch.setattr(settings, "memory_scope", "bogus")
    with pytest.raises(PluginUnavailable, match="MEMORY_SCOPE"):
        plugin._startup_check()
    monkeypatch.setattr(settings, "memory_scope", "global")
    plugin._startup_check()
    assert (tmp_path / "m").is_dir()


def test_the_tool_runs_through_the_langchain_interface(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "memory_dir", str(tmp_path / "mem"))
    props = plugin.memory.tool_call_schema.model_json_schema()["properties"]
    assert "runtime" not in props
    assert props["command"]["enum"] == [
        "view", "create", "str_replace", "insert", "delete", "rename"
    ]  # fmt: skip


def test_memory_is_off_by_default_and_unguarded():
    assert Settings(_env_file=None).memory_enabled is False
    assert Settings(_env_file=None).memory_scope == "global"
    assert memory_enabled() is False
    assert plugin.TOOL_NAME in mw.UNGUARDED_TOOLS
    assert load_plugins({"memory": ("src.memory.plugin", False)}) == []
    assert len(plugin.SKILL) < 700


def test_importing_the_agent_does_not_import_memory():
    code = (
        "import sys, os; os.environ.pop('MEMORY_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry, src.agent.graph\n"
        "bad = [m for m in sys.modules if m == 'src.memory' or m.startswith('src.memory.')]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]
