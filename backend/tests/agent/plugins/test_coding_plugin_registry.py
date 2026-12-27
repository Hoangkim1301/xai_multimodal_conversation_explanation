"""The coding plugin is off by default, never imported when off, and capped at its own limit."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage
from src.agent import middleware as mw
from src.agent.plugins import load_plugins
from src.agent.tools.registry import TOOLS
from src.config.runtime_config import coding_enabled
from src.config.settings import Settings, settings


def test_coding_is_off_by_default():
    assert Settings(_env_file=None).coding_enabled is False
    assert Settings(_env_file=None).coding_max_model_calls == 100


def test_coding_enabled_reads_the_setting(monkeypatch):
    monkeypatch.setattr(settings, "coding_enabled", True)
    assert coding_enabled() is True
    monkeypatch.setattr(settings, "coding_enabled", False)
    assert coding_enabled() is False


def test_bash_is_not_a_tool_when_coding_is_off():
    assert "bash" not in [tool.name for tool in TOOLS]
    assert load_plugins({"coding": ("src.coding.plugin", False)}) == []


def test_importing_the_agent_does_not_import_coding():
    code = (
        "import sys, os; os.environ.pop('CODING_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry, src.agent.graph\n"
        "bad = [m for m in sys.modules if m == 'src.coding' or m.startswith('src.coding.')]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


def test_the_guard_exempts_the_coding_tool_name():
    from src.coding.plugin import TOOL_NAME

    assert TOOL_NAME in mw.UNGUARDED_TOOLS
    # The render_spec, load_skill, widget, task and memory names are pinned in their own tests.
    expected = {TOOL_NAME, "render_spec", "load_skill", "build_widget", "edit_widget"}
    expected |= {"task", "task_status", "memory"}
    assert expected == mw.UNGUARDED_TOOLS


def _turn_with(ai_messages: int) -> dict:
    messages = [HumanMessage(content="go")] + [AIMessage(content="step")] * ai_messages
    return {"messages": messages}


def test_the_model_call_cap_is_15_with_coding_off(monkeypatch):
    monkeypatch.setattr(settings, "coding_enabled", False)
    assert mw.max_model_calls() == mw.MAX_MODEL_CALLS == 15
    turn = mw.TurnContext()
    assert turn.before_model(_turn_with(14), None) is None
    assert turn.before_model(_turn_with(15), None)["jump_to"] == "end"


def test_the_model_call_cap_is_100_with_coding_on(monkeypatch):
    monkeypatch.setattr(settings, "coding_enabled", True)
    assert mw.max_model_calls() == 100
    turn = mw.TurnContext()
    assert turn.before_model(_turn_with(99), None) is None
    assert turn.before_model(_turn_with(100), None)["jump_to"] == "end"


def test_the_coding_cap_follows_the_setting(monkeypatch):
    monkeypatch.setattr(settings, "coding_enabled", True)
    monkeypatch.setattr(settings, "coding_max_model_calls", 7)
    assert mw.max_model_calls() == 7
