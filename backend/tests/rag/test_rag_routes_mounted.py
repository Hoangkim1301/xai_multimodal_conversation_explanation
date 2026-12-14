"""The API app mounts the RAG routes only when the plugin is enabled and loaded."""

# ruff: noqa: S603 - test-only subprocess calls running this interpreter on a fixed snippet

import subprocess
import sys
from pathlib import Path

import pytest
from src.agent.tools import registry
from src.api import app as app_module

BACKEND = Path(__file__).resolve().parents[2]


def _paths(app) -> set[str]:
    # The OpenAPI paths are stable across FastAPI versions; newer ones keep included routers
    # nested, so app.routes no longer lists their paths.
    return set(app.openapi()["paths"])


def test_with_rag_off_the_api_app_has_no_rag_routes_and_imports_no_rag_code():
    code = (
        "import os, sys\n"
        "os.environ.pop('RAG_ENABLED', None)\n"
        "import src.api.app\n"
        "bad = sorted(m for m in sys.modules if m == 'src.rag' or m.startswith('src.rag.'))\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True, timeout=240
    )

    assert result.returncode == 0, result.stdout + result.stderr[-800:]


def test_with_no_loaded_plugin_the_app_has_no_rag_routes(monkeypatch):
    monkeypatch.setattr(registry, "LOADED_PLUGINS", [])

    app = app_module.create_app()

    assert not any(path.startswith("/rag") for path in _paths(app))


def test_with_the_rag_plugin_loaded_the_app_mounts_its_routes(monkeypatch):
    from src.rag.plugin import PLUGIN

    monkeypatch.setattr(registry, "LOADED_PLUGINS", [PLUGIN])

    app = app_module.create_app()

    paths = _paths(app)
    assert "/rag/uploads" in paths
    assert "/rag/uploads/{job_id}/estimate" in paths
    assert "/rag/jobs/{job_id}" in paths
    assert "/rag/jobs/{job_id}/cancel" in paths
    assert "/rag/documents" in paths
    assert "/rag/documents/{document_id}" in paths


@pytest.mark.parametrize("module", ["src.api", "src.api.app"])
def test_api_package_imports_do_not_load_rag_by_themselves(module):
    code = (
        "import sys, importlib\n"
        f"importlib.import_module({module!r})\n"
        "sys.exit(1 if any(m.startswith('src.rag') for m in sys.modules) else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=BACKEND, capture_output=True, text=True, timeout=240
    )

    assert result.returncode == 0, result.stderr[-800:]
