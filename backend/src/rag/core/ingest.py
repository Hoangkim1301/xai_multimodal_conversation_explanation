"""Ingest one document: validate, chunk, embed and store, replacing any earlier copy."""

from dataclasses import dataclass

from src.rag.core.ids import chunk_id, document_id
from src.rag.core.types import Chunk, Chunker, ChunkStore, Embedder, Scope

SUPPORTED_SUFFIXES = (".md", ".txt")


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    chunks: int


def ingest_bytes(
    *,
    source: str,
    content: bytes,
    scope: Scope,
    chunker: Chunker,
    embedder: Embedder,
    store: ChunkStore,
) -> IngestResult:
    """Store one document. The same scope, name and bytes always replace the same document.

    Raises ``ValueError`` for an unsupported file type, bytes that are not UTF-8, or a file
    with no text. Callers (the CLI and, later, the upload route) report these to the user.
    """
    if not source.lower().endswith(SUPPORTED_SUFFIXES):
        raise ValueError(f"Unsupported file type for '{source}': use a .md or .txt file.")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"'{source}' is not UTF-8 text.") from exc

    spans = chunker.split(text)
    if not spans:
        raise ValueError(f"'{source}' has no text to index.")

    doc = document_id(scope=scope.storage_label, source=source, content=content)
    chunks = [
        Chunk(
            chunk_id=chunk_id(doc, index),
            document_id=doc,
            text=span.text,
            source=source,
            scope=scope.storage_label,
            start=span.start,
            end=span.end,
        )
        for index, span in enumerate(spans)
    ]
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    store.replace_document(doc, chunks, vectors)
    return IngestResult(document_id=doc, chunks=len(chunks))
