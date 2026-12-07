"""Integration: the reranker toggles the order of real search results on the real store.

Uses the rag-postgres container from ``test_rag_postgres_docker``. Only the embedder and the
reranker are fake. Marked ``rag_integration``; skipped without Docker.
"""

import uuid
from pathlib import Path

import pytest
from test_rag_postgres_docker import (  # noqa: F401
    _docker_available,
    live_store,
    rag_database_url,
)

from src.config.settings import settings
from src.rag import service
from src.rag.core.rerank import RerankerUnavailable
from src.rag.core.types import RagConfig, Scope
from src.rag.plugins import rerankers

pytestmark = [
    pytest.mark.rag_integration,
    pytest.mark.skipif(not _docker_available(), reason="Docker is not available"),
]


class PreferZeta:
    """Moves the passage that mentions 'zeta' to the front, and keeps the rest in order."""

    def rerank(self, query, docs):
        return sorted(docs, key=lambda d: "zeta" not in d.text)


def _ingest(tmp_path: Path, name: str, text: str, scope: Scope) -> None:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    service.ingest_file(path, scope)


@pytest.fixture
def three_passages(live_store, tmp_path, monkeypatch):  # noqa: F811
    """Three passages in a scope of their own. Returns the query, the scope and the unique tag."""
    tag = uuid.uuid4().hex[:8]
    scope = Scope.for_model(f"rerank-{tag}")
    _ingest(tmp_path, f"{tag}-a.md", f"gauge gauge gauge {tag}", scope)
    _ingest(tmp_path, f"{tag}-b.md", f"gauge beta {tag}", scope)
    _ingest(tmp_path, f"{tag}-c.md", f"zeta unrelated {tag}", scope)
    monkeypatch.setattr(settings, "rag_retriever", "dense")
    return f"gauge {tag}", scope, tag


def _my_sources(chunks, tag):
    return [c.source for c in chunks if tag in c.source]


def test_the_reranker_toggles_the_order_per_query_on_the_real_store(three_passages, monkeypatch):
    query, scope, tag = three_passages
    monkeypatch.setattr(rerankers, "build_reranker", lambda kind: PreferZeta())

    plain, plain_mode = service.retrieve(query, RagConfig(scope=scope, top_k=3, reranker="none"))
    reranked, reranked_mode = service.retrieve(
        query, RagConfig(scope=scope, top_k=3, reranker="endpoint")
    )

    assert _my_sources(plain, tag)[0] == f"{tag}-a.md"
    assert _my_sources(reranked, tag)[0] == f"{tag}-c.md"
    assert plain_mode == "dense"
    assert reranked_mode == "dense, reranked by endpoint"


def test_a_reranker_that_cannot_be_built_keeps_the_retrieved_order(three_passages, monkeypatch):
    query, scope, tag = three_passages

    def unavailable(kind):
        raise RerankerUnavailable("no reranker endpoint")

    monkeypatch.setattr(rerankers, "build_reranker", unavailable)

    chunks, mode = service.retrieve(query, RagConfig(scope=scope, top_k=3, reranker="endpoint"))

    assert _my_sources(chunks, tag)[0] == f"{tag}-a.md"
    assert mode == "dense, rerank skipped: no reranker endpoint"
