"""RAG on but the store missing: the tool is not registered and the agent still imports and runs."""

# ruff: noqa: S603, S607 - test runs a fresh interpreter on the repo's own module
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.agent.plugins import PluginUnavailable, load_plugins
from src.config.settings import settings
from src.rag import plugin as rag_plugin

BACKEND = Path(__file__).resolve().parents[3]
CLOSED_PORT_URL = "postgresql://rag:not-a-password@127.0.0.1:1/rag"
NO_STORE_CODE = (
    "import json\n"
    "from src.agent.tools.registry import TOOLS\n"
    "import src.agent.graph\n"
    "print(json.dumps(sorted(t.name for t in TOOLS)))\n"
)


def _registry_tools_in_fresh_process(env_overrides: dict) -> list[str]:
    env = {**os.environ, "RAG_ENABLED": "true", **env_overrides}
    result = subprocess.run(
        [sys.executable, "-c", NO_STORE_CODE],
        cwd=BACKEND,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert result.returncode == 0, result.stderr[-800:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_startup_check_without_a_url_reports_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "rag_database_url", "")

    with pytest.raises(PluginUnavailable, match="RAG_DATABASE_URL"):
        rag_plugin.PLUGIN.startup_check()


def test_startup_check_with_an_unreachable_store_reports_unavailable(monkeypatch):
    monkeypatch.setattr(settings, "rag_database_url", CLOSED_PORT_URL)

    started = time.monotonic()
    with pytest.raises(PluginUnavailable, match="unreachable"):
        rag_plugin.PLUGIN.startup_check()
    assert time.monotonic() - started < 10


def test_an_unavailable_rag_plugin_contributes_no_tools(monkeypatch):
    monkeypatch.setattr(settings, "rag_database_url", CLOSED_PORT_URL)

    assert load_plugins({"rag": ("src.rag.plugin", True)}) == []


def test_agent_imports_without_the_rag_tool_when_the_store_is_missing():
    names = _registry_tools_in_fresh_process({"RAG_DATABASE_URL": CLOSED_PORT_URL})

    assert "search_documents" not in names
    assert len(names) == 11


def test_agent_imports_without_the_rag_tool_when_no_url_is_configured():
    names = _registry_tools_in_fresh_process({"RAG_DATABASE_URL": ""})

    assert "search_documents" not in names
    assert len(names) == 11
