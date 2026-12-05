"""With RAG off (the default) the core loads nothing from the RAG plugin."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import subprocess
import sys
import time

from src.agent.plugins import load_plugins, turn_plugins
from src.agent.tools.registry import TOOLS, discover_tools
from src.config.runtime_config import rag_enabled
from src.config.settings import Settings, settings


def test_rag_is_disabled_by_default():
    assert Settings(_env_file=None).rag_enabled is False


def test_rag_enabled_reads_the_setting(monkeypatch):
    monkeypatch.setattr(settings, "rag_enabled", True)
    assert rag_enabled() is True
    monkeypatch.setattr(settings, "rag_enabled", False)
    assert rag_enabled() is False


BASELINE_TOOL_NAMES = [
    "explain_how_to_be_that",
    "explain_how_to_still_be_this",
    "explain_why_not",
    "get_data_information",
    "get_global_explanation",
    "get_llm_opinion",
    "get_local_explanation",
    "get_model_information",
    "get_model_performance",
    "get_output_information",
    "get_prediction",
]


def test_tool_list_unchanged_when_rag_off():
    assert [t.name for t in TOOLS] == [t.name for t in discover_tools()]
    assert len(TOOLS) == 11


def test_registered_tool_names_are_the_pre_rag_set_when_rag_off():
    # Pinned to the tools on main before the RAG plugin. The schema and prompt were also compared
    # with main (same tool descriptions and argument schemas, same system prompt text).
    assert sorted(t.name for t in TOOLS) == BASELINE_TOOL_NAMES


def test_rag_off_hides_no_tools_and_adds_no_skill_text():
    turn = turn_plugins(load_plugins({"rag": ("src.rag.plugin", False)}))

    assert turn.hidden_tools == frozenset()
    assert turn.skills == ()


def test_middleware_import_does_not_import_rag():
    code = (
        "import sys, os; os.environ.pop('RAG_ENABLED', None)\n"
        "import src.agent.middleware, src.agent.tools.registry\n"
        "bad = [m for m in sys.modules if m == 'src.rag' or m.startswith('src.rag.')]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


def test_graph_import_does_not_import_rag():
    code = (
        "import sys, os; os.environ.pop('RAG_ENABLED', None)\n"
        "import src.agent.graph\n"
        "bad = [m for m in sys.modules if m == 'src.rag' or m.startswith('src.rag.')]\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-500:]


def test_off_plugin_adds_negligible_overhead():
    start = time.perf_counter()
    for _ in range(1000):
        load_plugins({"rag": ("src.rag.plugin", False)})
    per_call = (time.perf_counter() - start) / 1000
    assert per_call < 0.001  # an off plugin is a dict lookup, far below a turn's latency
