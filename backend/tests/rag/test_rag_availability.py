"""The document gate: a cached count, refreshed on ingest and delete, fail-soft on a dead store."""

from types import SimpleNamespace

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore
from src.agent.plugins import turn_plugins
from src.rag import availability, service
from src.rag.core.ingest import ingest_bytes
from src.rag.core.types import Scope
from src.rag.plugins.chunking import FixedChunker


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def tick(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(availability, "time", SimpleNamespace(monotonic=lambda: fake.now))
    availability.invalidate()
    yield fake
    availability.invalidate()


@pytest.fixture
def counts(monkeypatch):
    """Replace the store read with a counter the test controls."""
    state = {"documents": 0, "reads": 0, "fail": False}

    def list_documents():
        state["reads"] += 1
        if state["fail"]:
            raise service.RagUnavailable("store is down")
        return [SimpleNamespace(scope="global")] * state["documents"]

    monkeypatch.setattr(service, "list_documents", list_documents)
    return state


def test_the_count_is_read_once_within_the_ttl(clock, counts):
    counts["documents"] = 2

    assert availability.documents_indexed() is True
    clock.tick(availability.TTL_S - 1)
    assert availability.documents_indexed() is True

    assert counts["reads"] == 1


def test_the_count_is_read_again_after_the_ttl(clock, counts):
    counts["documents"] = 1
    assert availability.documents_indexed() is True

    counts["documents"] = 0
    clock.tick(availability.TTL_S + 1)

    assert availability.documents_indexed() is False
    assert counts["reads"] == 2


def test_invalidate_forces_a_read_before_the_ttl_ends(clock, counts):
    counts["documents"] = 0
    assert availability.documents_indexed() is False

    counts["documents"] = 1
    availability.invalidate()

    assert availability.documents_indexed() is True


def test_an_unreachable_store_counts_as_no_documents(clock, counts):
    counts["fail"] = True

    assert availability.documents_indexed() is False


def test_deleting_a_document_refreshes_the_gate(clock, monkeypatch):
    store = InMemoryStore()
    chunker = FixedChunker(chunk_size=300, chunk_overlap=20)
    ingested = ingest_bytes(
        source="shap.md",
        content=b"SHAP attributes a prediction.",
        scope=Scope.global_only(),
        chunker=chunker,
        embedder=FakeEmbedder(),
        store=store,
    )
    monkeypatch.setattr(
        service,
        "runtime",
        lambda: service.RagRuntime(store=store, embedder=None, chunker=chunker),
    )
    assert availability.documents_indexed() is True

    service.delete_document(ingested.document_id)

    assert availability.documents_indexed() is False


def test_a_failing_gate_leaves_its_plugin_out_of_the_turn():
    from langchain_core.tools import tool
    from src.agent.plugins import Plugin

    @tool
    def probe_tool(query: str) -> str:
        """Probe."""
        return query

    def broken() -> bool:
        raise RuntimeError("gate exploded")

    plugin = Plugin(name="x", tools=[probe_tool], skill="x skill", active=broken)

    turn = turn_plugins([plugin])

    assert turn.hidden_tools == {"probe_tool"}
    assert turn.skills == ()


def test_only_global_documents_count(clock, monkeypatch):
    """Eval scopes are stored in the same table but are not searched, so they do not count."""
    monkeypatch.setattr(
        service,
        "list_documents",
        lambda: [SimpleNamespace(scope="eval-vlm-structure-2000")],
    )

    assert availability.documents_indexed() is False
