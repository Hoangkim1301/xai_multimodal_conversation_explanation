"""Tests for the opt-in Langfuse tracing helpers."""

import ast
import builtins
import logging
import sys
import time
import types
from pathlib import Path
from typing import TypedDict

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from src.agent import tracing
from src.agent.graph import builder

_LANGFUSE_VARIABLES = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
)


@pytest.fixture(autouse=True)
def clean_langfuse_env(monkeypatch):
    for name in _LANGFUSE_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def _configure(monkeypatch, host_variable: str = "LANGFUSE_HOST") -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv(host_variable, "http://localhost:3000")


def _install_fake_langfuse(monkeypatch, handler_class: type) -> None:
    package = types.ModuleType("langfuse")
    module = types.ModuleType("langfuse.langchain")
    module.CallbackHandler = handler_class
    package.langchain = module
    monkeypatch.setitem(sys.modules, "langfuse", package)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", module)


class _State(TypedDict):
    x: int


def _tiny_graph() -> CompiledStateGraph:
    tiny = StateGraph(_State)
    tiny.add_node("bump", lambda state: {"x": state["x"] + 1})
    tiny.add_edge(START, "bump")
    tiny.add_edge("bump", END)
    return tiny.compile()


class _Recorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.chain_names: list[str | None] = []

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.chain_names.append(kwargs.get("name"))


def test_tracing_is_off_when_nothing_is_configured():
    assert tracing.tracing_requested() is False
    assert tracing.make_callbacks() == []


@pytest.mark.parametrize(
    "missing",
    [
        ("LANGFUSE_PUBLIC_KEY",),
        ("LANGFUSE_SECRET_KEY",),
        ("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    ],
)
def test_tracing_is_off_when_a_required_value_is_missing(monkeypatch, missing):
    _configure(monkeypatch)
    for name in missing:
        monkeypatch.delenv(name, raising=False)

    assert tracing.tracing_requested() is False
    assert tracing.make_callbacks() == []


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_values_count_as_off(monkeypatch, blank):
    _configure(monkeypatch)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", blank)

    assert tracing.tracing_requested() is False


def test_one_handler_is_returned_when_configured(monkeypatch):
    handler_class = type("FakeHandler", (BaseCallbackHandler,), {})
    _install_fake_langfuse(monkeypatch, handler_class)
    _configure(monkeypatch)

    [handler] = tracing.make_callbacks()

    assert isinstance(handler, handler_class)


def test_the_host_can_come_from_langfuse_base_url(monkeypatch):
    handler_class = type("FakeHandler", (BaseCallbackHandler,), {})
    _install_fake_langfuse(monkeypatch, handler_class)
    _configure(monkeypatch, host_variable="LANGFUSE_BASE_URL")

    assert len(tracing.make_callbacks()) == 1


def test_a_missing_package_logs_a_warning_and_turns_tracing_off(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "langfuse.langchain", None)
    _configure(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="src.agent.tracing"):
        assert tracing.make_callbacks() == []

    assert "could not be imported" in caplog.text


def test_a_non_import_error_turns_tracing_off_with_a_warning(monkeypatch, caplog):
    real_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "langfuse.langchain":
            raise AttributeError("module 'langfuse' has no attribute 'langchain'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    _configure(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="src.agent.tracing"):
        assert tracing.make_callbacks() == []

    assert "raised an unexpected error on import" in caplog.text
    assert "AttributeError" in caplog.text


def test_a_failing_handler_logs_a_warning_and_turns_tracing_off(monkeypatch, caplog):
    class ExplodingHandler:
        def __init__(self) -> None:
            raise RuntimeError("bad configuration")

    _install_fake_langfuse(monkeypatch, ExplodingHandler)
    _configure(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="src.agent.tracing"):
        assert tracing.make_callbacks() == []

    assert "Could not create the Langfuse callback handler" in caplog.text


def test_with_tracing_returns_the_graph_itself_when_tracing_is_off():
    compiled = _tiny_graph()

    assert tracing.with_tracing(compiled) is compiled


def test_with_tracing_delivers_graph_events_to_the_handler(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(tracing, "make_callbacks", lambda: [recorder])

    traced = tracing.with_tracing(_tiny_graph())
    result = traced.invoke({"x": 1})

    assert result == {"x": 2}
    assert recorder.chain_names


def test_traced_real_graph_keeps_its_type_and_context_schema(monkeypatch):
    monkeypatch.setattr(tracing, "make_callbacks", lambda: [_Recorder()])

    traced = tracing.with_tracing(builder.compile())

    assert isinstance(traced, CompiledStateGraph)
    assert "thread_id" in traced.get_context_jsonschema()["properties"]


def test_the_exported_graph_is_still_a_compiled_graph():
    from src.agent.graph import graph

    assert isinstance(graph, CompiledStateGraph)
    assert "thread_id" in graph.get_context_jsonschema()["properties"]


def test_langfuse_is_not_imported_by_the_framework_free_layers():
    source_root = Path(tracing.__file__).resolve().parents[1]
    offenders = []
    for layer in ("xai", "conv"):
        for path in (source_root / layer).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(name == "langfuse" or name.startswith("langfuse.") for name in names):
                    offenders.append(str(path))

    assert offenders == []


def test_an_unreachable_langfuse_server_does_not_break_a_run(monkeypatch):
    pytest.importorskip("langfuse")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")  # nothing listens on port 9

    traced = tracing.with_tracing(_tiny_graph())
    started = time.monotonic()
    result = traced.invoke({"x": 1})

    assert result == {"x": 2}
    assert time.monotonic() - started < 10
