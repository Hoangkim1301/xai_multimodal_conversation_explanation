"""search_documents: cited passages from dense search, scoped, bounded, and never raising."""

import time

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore

from src.config.settings import settings
from src.rag import service
from src.rag.core.ingest import ingest_bytes
from src.rag.core.retrieval import DenseRetriever
from src.rag.core.types import Scope
from src.rag.plugin import search_documents
from src.rag.plugins.chunking import FixedChunker


@pytest.fixture
def store():
    store = InMemoryStore()
    embedder = FakeEmbedder()
    chunker = FixedChunker(chunk_size=300, chunk_overlap=20)
    for name, scope, text in [
        ("shap.md", Scope.global_only(), "SHAP attributes a prediction to each feature."),
        ("secret.md", Scope.for_model("model-a"), "Model A was trained on private loan data."),
    ]:
        ingest_bytes(
            source=name,
            content=text.encode(),
            scope=scope,
            chunker=chunker,
            embedder=embedder,
            store=store,
        )
    return store


@pytest.fixture
def runtime_with(monkeypatch, store):
    def install(retriever=None):
        embedder = FakeEmbedder()
        active = retriever or DenseRetriever(store=store, embedder=embedder)
        built = service.RagRuntime(
            retriever=active,
            store=store,
            embedder=embedder,
            chunker=FixedChunker(chunk_size=300, chunk_overlap=20),
        )
        monkeypatch.setattr(service, "runtime", lambda: built)

    return install


def test_result_cites_the_source_file_and_states_the_dense_mode(runtime_with):
    runtime_with()

    text = search_documents.invoke({"query": "attributes a prediction to each feature"})

    assert "mode: dense" in text
    assert "[1] shap.md (chars 0-" in text
    assert "SHAP attributes a prediction" in text


def test_model_scope_hides_another_models_documents(runtime_with):
    runtime_with()

    text = search_documents.invoke({"query": "private loan data", "model_id": "model-b"})

    assert "private loan data" not in text
    assert "secret.md" not in text


def test_the_owning_model_sees_its_own_document(runtime_with):
    runtime_with()

    text = search_documents.invoke({"query": "private loan data", "model_id": "model-a"})

    assert "secret.md" in text


def test_an_unavailable_store_returns_an_error_string_and_does_not_raise(monkeypatch):
    def unavailable():
        raise service.RagUnavailable("RAG_DATABASE_URL is not set")

    monkeypatch.setattr(service, "runtime", unavailable)

    text = search_documents.invoke({"query": "anything"})

    assert text.startswith("ERROR:")
    assert "RAG_DATABASE_URL" in text


def test_a_failing_search_returns_an_error_string_and_does_not_raise(runtime_with):
    class BrokenRetriever:
        def retrieve(self, query, config):
            raise ConnectionError("connection refused")

    runtime_with(BrokenRetriever())

    text = search_documents.invoke({"query": "anything"})

    assert text.startswith("ERROR:")
    assert "connection refused" in text


def test_a_slow_search_times_out_with_an_error_string(runtime_with, monkeypatch):
    class SlowRetriever:
        def retrieve(self, query, config):
            time.sleep(1.5)
            return []

    runtime_with(SlowRetriever())
    monkeypatch.setattr(settings, "rag_tool_timeout_s", 0.2)

    started = time.monotonic()
    text = search_documents.invoke({"query": "anything"})

    assert text.startswith("ERROR:") and "timed out" in text
    assert time.monotonic() - started < 1.0


def test_returned_text_stays_within_the_configured_budget(runtime_with, monkeypatch):
    runtime_with()
    monkeypatch.setattr(settings, "rag_tool_max_chars", 150)

    text = search_documents.invoke({"query": "feature"})

    assert len(text) <= 150
