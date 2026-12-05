"""Ingest one document: validate, parse, chunk, embed and store, replacing any earlier copy.

``progress`` and ``cancel`` are optional hooks for background jobs. ``cancel()`` is checked at
every stage boundary and between embedding batches; a true answer raises ``IngestCancelled``
before the store is touched. The store write is one transaction, so a document is either fully
indexed or not at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from src.rag.core.ids import chunk_id, document_id
from src.rag.core.types import Chunk, Chunker, ChunkStore, Embedder, Scope

SUPPORTED_SUFFIXES = (".md", ".txt")
EMBED_BATCH_SIZE = 32


class IngestCancelled(Exception):
    """The caller asked to stop. Nothing was written for this document."""


class ParserUnavailable(RuntimeError):
    """A file type needs a parser this build does not have (for example PDF before ticket #248)."""


@dataclass(frozen=True)
class IngestResult:
    document_id: str
    chunks: int


@dataclass(frozen=True)
class IngestProgress:
    """What the job is doing now. Page counts stay None for formats without pages (md, txt)."""

    stage: str  # "parsing" | "chunking" | "embedding" | "storing"
    pages_done: int | None = None
    pages_total: int | None = None
    chunks_done: int = 0
    chunks_total: int = 0


ProgressFn = Callable[[IngestProgress], None]
CancelCheck = Callable[[], bool]


class PdfParser(Protocol):
    def page_count(self, content: bytes) -> int: ...

    def parse(
        self, content: bytes, *, progress: ProgressFn | None, cancel: CancelCheck | None
    ) -> str:
        """Return the document as markdown. Report page progress and check ``cancel`` per page."""
        ...


def ingest_bytes(
    *,
    source: str,
    content: bytes,
    scope: Scope,
    chunker: Chunker,
    embedder: Embedder,
    store: ChunkStore,
    pdf_parser: PdfParser | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelCheck | None = None,
) -> IngestResult:
    """Store one document. The same scope, name and bytes always replace the same document.

    Raises ``ValueError`` for an unsupported file type, bytes that are not UTF-8, or a file
    with no text. A PDF without ``pdf_parser`` is refused the same way. Raises
    ``ParserUnavailable`` when a PDF parser is given but cannot run, and ``IngestCancelled``
    when ``cancel()`` says so. Callers (the CLI and the job runner) report these.
    """
    suffix = _suffix(source)
    if suffix == ".pdf" and pdf_parser is not None:
        _check_cancel(cancel)
        _report(progress, IngestProgress(stage="parsing"))
        text = pdf_parser.parse(content, progress=progress, cancel=cancel)
    elif suffix in SUPPORTED_SUFFIXES:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"'{source}' is not UTF-8 text.") from exc
    else:
        raise ValueError(f"Unsupported file type for '{source}': use a .md or .txt file.")

    _check_cancel(cancel)
    _report(progress, IngestProgress(stage="chunking"))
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

    vectors: list[list[float]] = []
    for offset in range(0, len(chunks), EMBED_BATCH_SIZE):
        _check_cancel(cancel)
        batch = chunks[offset : offset + EMBED_BATCH_SIZE]
        vectors.extend(embedder.embed_documents([chunk.text for chunk in batch]))
        _report(
            progress,
            IngestProgress(
                stage="embedding",
                chunks_done=offset + len(batch),
                chunks_total=len(chunks),
            ),
        )

    _check_cancel(cancel)
    _report(
        progress, IngestProgress(stage="storing", chunks_done=len(chunks), chunks_total=len(chunks))
    )
    store.replace_document(doc, chunks, vectors)
    return IngestResult(document_id=doc, chunks=len(chunks))


def _suffix(source: str) -> str:
    dot = source.lower().rfind(".")
    return source.lower()[dot:] if dot >= 0 else ""


def _check_cancel(cancel: CancelCheck | None) -> None:
    if cancel is not None and cancel():
        raise IngestCancelled("ingestion was cancelled")


def _report(progress: ProgressFn | None, event: IngestProgress) -> None:
    if progress is not None:
        progress(event)
