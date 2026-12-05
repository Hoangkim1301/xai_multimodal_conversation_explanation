"""Each document search is one Langfuse retriever span with its config and shown chunk ids."""

import contextlib
import sys
import types

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore

from src.config.settings import settings
from src.rag import service, telemetry
from src.rag.core.ingest import ingest_bytes
from src.rag.core.types import Scope
from src.rag.plugins.chunking import FixedChunker


@pytest.fixture
def store():
    store = InMemoryStore()
    chunker = FixedChunker(chunk_size=300, chunk_overlap=20)
    ingest_bytes(
        source="shap.md",
        content=b"SHAP attributes a prediction to each feature.",
        scope=Scope.global_only(),
        chunker=chunker,
        embedder=FakeEmbedder(),
        store=store,
    )
    return store


@pytest.fixture
def runtime_over(monkeypatch, store):
    monkeypatch.setattr(settings, "rag_retriever", "dense")
    built = service.RagRuntime(
        store=store, embedder=FakeEmbedder(), chunker=FixedChunker(chunk_size=300, chunk_overlap=20)
    )
    monkeypatch.setattr(service, "runtime", lambda: built)


class _Span:
    def __init__(self, sink: dict) -> None:
        self.sink = sink

    def update(self, **fields) -> None:
        self.sink.setdefault("updates", []).append(fields)


class _FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.spans: list[dict] = []

    def start_as_current_observation(self, **kwargs):
        self.calls.append(kwargs)
        sink: dict = {}
        self.spans.append(sink)
        return contextlib.nullcontext(_Span(sink))


@pytest.fixture
def fake_langfuse(monkeypatch):
    """A stand-in ``langfuse`` module: records what the search asks it to open."""
    client = _FakeClient()
    module = types.ModuleType("langfuse")
    module.get_client = lambda: client
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setattr(telemetry, "tracing_requested", lambda: True)
    return client


def test_with_langfuse_off_no_client_is_opened(monkeypatch, runtime_over):
    module = types.ModuleType("langfuse")

    def refuse():
        raise AssertionError("Langfuse must not be touched when tracing is off")

    module.get_client = refuse
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setattr(telemetry, "tracing_requested", lambda: False)

    text, artifact = service.search_passages("SHAP", None)

    assert "shap.md" in text
    assert artifact["passages"]


def test_a_search_is_one_retriever_span_with_config_and_chunk_ids(fake_langfuse, runtime_over):
    text, artifact = service.search_passages("SHAP attributes", None)

    [call] = fake_langfuse.calls
    assert call["name"] == "rag.search"
    assert call["as_type"] == "retriever"
    assert call["input"] == {"query": "SHAP attributes"}
    config = call["metadata"]["rag_config"]
    assert config["retriever"] == "dense"
    assert config["top_k"] == settings.rag_top_k
    assert config["rrf_k"] == settings.rag_rrf_k
    assert config["scope"] == {"model_id": None}
    assert call["metadata"]["max_tokens"] == settings.rag_tool_max_tokens
    [span] = fake_langfuse.spans
    [update] = span["updates"]
    shown = [passage["chunk_id"] for passage in artifact["passages"]]
    assert update["output"]["chunk_ids"] == shown
    assert shown


def test_a_broken_langfuse_client_does_not_break_the_search(monkeypatch, runtime_over):
    module = types.ModuleType("langfuse")

    def broken():
        raise RuntimeError("client cannot start")

    module.get_client = broken
    monkeypatch.setitem(sys.modules, "langfuse", module)
    monkeypatch.setattr(telemetry, "tracing_requested", lambda: True)

    text, artifact = service.search_passages("SHAP", None)

    assert "shap.md" in text
    assert artifact["passages"]
