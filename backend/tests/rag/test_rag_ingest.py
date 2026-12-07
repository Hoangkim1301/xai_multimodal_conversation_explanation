"""Ingest: a markdown or text file becomes cited chunks in the store, idempotently."""

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore

from src.rag.core.ingest import ingest_bytes
from src.rag.core.types import Scope
from src.rag.plugins.chunking import FixedChunker

NOTES = (
    b"# Notes on SHAP\n\n"
    + b"SHAP assigns each feature an additive importance value for one prediction. " * 12
)


def _ingest(store, *, name="notes.md", content=NOTES, scope=None):
    return ingest_bytes(
        source=name,
        content=content,
        scope=scope or Scope.global_only(),
        chunker=FixedChunker(chunk_size=200, chunk_overlap=20),
        embedder=FakeEmbedder(),
        store=store,
    )


def _stored(store, labels=("global",)):
    return store.dense_search(FakeEmbedder().embed_query("shap"), labels, k=1000)


def test_markdown_file_is_chunked_and_stored_with_source_and_offsets():
    store = InMemoryStore()

    result = _ingest(store)

    chunks = _stored(store)
    assert result.chunks == len(chunks) > 1
    assert {c.source for c in chunks} == {"notes.md"}
    assert {c.scope for c in chunks} == {"global"}
    for chunk in chunks:
        assert NOTES.decode()[chunk.start : chunk.end] == chunk.text


def test_reingesting_the_same_file_replaces_its_chunks_instead_of_duplicating_them():
    store = InMemoryStore()
    first = _ingest(store)

    second = _ingest(store)

    assert second.document_id == first.document_id
    assert len(_stored(store)) == first.chunks


def test_a_model_scoped_ingest_is_stored_under_the_model_id():
    store = InMemoryStore()

    _ingest(store, scope=Scope.for_model("model-a"))

    assert _stored(store, labels=("model-a",))
    assert _stored(store, labels=("global",)) == []


def test_only_markdown_text_and_pdf_files_are_accepted():
    with pytest.raises(ValueError, match=r"\.md, \.txt or \.pdf"):
        _ingest(InMemoryStore(), name="paper.docx", content=b"PK\x03\x04")


def test_a_file_with_no_text_is_refused():
    with pytest.raises(ValueError, match="no text"):
        _ingest(InMemoryStore(), name="empty.txt", content=b"  \n\t ")
