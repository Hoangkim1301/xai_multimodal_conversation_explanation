"""Ingest one document: parse, chunk, embed and store, replacing any earlier copy.

``.md`` and ``.txt`` are read as text; ``.pdf`` goes through a parser (VLM or pdfplumber). The
parsed markdown is stored with the chunks, in the same transaction, so re-chunking
(``rechunk_document``) never calls a parser again.

``progress`` and ``cancel`` are optional hooks for background jobs. ``cancel()`` is checked at
every stage boundary, per parsed page and between embedding batches; a true answer raises
``IngestCancelled`` before the store is touched. The store write is one transaction, so a
document is either fully indexed or not at all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from src.rag.core.ids import chunk_id, document_id
from src.rag.core.pages import strip_page_markers
from src.rag.core.structure import normalize_headings
from src.rag.core.types import Chunk, Chunker, ChunkStore, DocumentRecord, Embedder, Scope, Span

SUPPORTED_SUFFIXES = (".md", ".txt", ".pdf")
TEXT_SUFFIXES = (".md", ".txt")
EMBED_BATCH_SIZE = 32


class IngestCancelled(Exception):
    """The caller asked to stop. Nothing was written for this document."""


class ParserUnavailable(RuntimeError):
    """A PDF parser cannot run in this build or configuration (for example RAG_PARSER=text)."""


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


class Parser(Protocol):
    """Turns a file into markdown. ``name`` is recorded with the document."""

    name: str

    def page_count(self, content: bytes) -> int: ...

    def parse(
        self,
        source: str,
        content: bytes,
        *,
        progress: ProgressFn | None,
        cancel: CancelCheck | None,
    ) -> str:
        """Return the document as markdown. Report page progress and check ``cancel`` per page."""
        ...


class TextParser:
    """Markdown and plain text are already the stored form: decode them, nothing else."""

    name = "text"

    def page_count(self, content: bytes) -> int:
        return 0

    def parse(
        self,
        source: str,
        content: bytes,
        *,
        progress: ProgressFn | None = None,
        cancel: CancelCheck | None = None,
    ) -> str:
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"'{source}' is not UTF-8 text.") from exc


def ingest_bytes(
    *,
    source: str,
    content: bytes,
    scope: Scope,
    chunker: Chunker,
    embedder: Embedder | None,
    store: ChunkStore,
    parser: Parser | None = None,
    progress: ProgressFn | None = None,
    cancel: CancelCheck | None = None,
) -> IngestResult:
    """Store one document. The same scope, name and bytes always replace the same document.

    Raises ``ValueError`` for an unsupported file type, bytes that are not UTF-8, a PDF without
    ``parser``, or a file with no text. Raises ``IngestCancelled`` when ``cancel()`` says so.
    Callers (the CLI and the job runner) report these.
    """
    suffix = _suffix(source)
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported file type for '{source}': use a .md, .txt or .pdf file.")
    if suffix in TEXT_SUFFIXES:
        active: Parser = TextParser()
    elif parser is None:
        raise ValueError(
            f"'{source}' is a PDF and needs a parser: set RAG_PARSER to vlm or pdfplumber."
        )
    else:
        active = parser

    check_cancel(cancel)
    report(progress, IngestProgress(stage="parsing"))
    markdown = normalize_headings(active.parse(source, content, progress=progress, cancel=cancel))
    if not markdown.strip():
        raise ValueError(f"'{source}' has no text to index.")

    doc = document_id(scope=scope.storage_label, source=source, content=content)
    return _store(
        doc_id=doc,
        source=source,
        scope_label=scope.storage_label,
        markdown=markdown,
        parser_name=active.name,
        chunker=chunker,
        embedder=embedder,
        store=store,
        progress=progress,
        cancel=cancel,
    )


def rechunk_document(
    doc_id: str,
    *,
    chunker: Chunker,
    embedder: Embedder | None,
    store: ChunkStore,
) -> IngestResult:
    """Chunk and embed a stored document again from its parsed markdown. No parser is called."""
    record = store.get(doc_id)
    if record is None:
        raise ValueError(f"No stored document '{doc_id}'.")
    return _store(
        doc_id=record.document_id,
        source=record.source,
        scope_label=record.scope,
        markdown=record.markdown,
        parser_name=record.parser,
        chunker=chunker,
        embedder=embedder,
        store=store,
        progress=None,
        cancel=None,
    )


def _store(
    *,
    doc_id: str,
    source: str,
    scope_label: str,
    markdown: str,
    parser_name: str,
    chunker: Chunker,
    embedder: Embedder | None,
    store: ChunkStore,
    progress: ProgressFn | None,
    cancel: CancelCheck | None,
) -> IngestResult:
    check_cancel(cancel)
    report(progress, IngestProgress(stage="chunking"))
    spans = chunker.split(markdown)
    if not spans:
        raise ValueError(f"'{source}' has no text to index.")

    chunks = [
        Chunk(
            chunk_id=chunk_id(doc_id, index),
            document_id=doc_id,
            text=_embedded_text(span),
            source=source,
            scope=scope_label,
            start=span.start,
            end=span.end,
            section=span.section,
        )
        for index, span in enumerate(spans)
    ]

    # Without an embedder the chunks are stored with no vector and found by keyword search.
    vectors: list[list[float] | None] = [] if embedder else [None] * len(chunks)
    for offset in range(0, len(chunks) if embedder else 0, EMBED_BATCH_SIZE):
        check_cancel(cancel)
        batch = chunks[offset : offset + EMBED_BATCH_SIZE]
        vectors.extend(embedder.embed_documents([chunk.text for chunk in batch]))
        report(
            progress,
            IngestProgress(
                stage="embedding",
                chunks_done=offset + len(batch),
                chunks_total=len(chunks),
            ),
        )

    check_cancel(cancel)
    report(
        progress, IngestProgress(stage="storing", chunks_done=len(chunks), chunks_total=len(chunks))
    )
    record = DocumentRecord(
        document_id=doc_id,
        source=source,
        scope=scope_label,
        parser=parser_name,
        chunker=chunker.name,
        markdown=markdown,
    )
    store.replace_document(doc_id, chunks, vectors, record=record)
    return IngestResult(document_id=doc_id, chunks=len(chunks))


def _embedded_text(span: Span) -> str:
    """The section path leads each structured chunk, so it is embedded and searchable. A
    contextual chunk's note follows the path, so dense and BM25 search both see it.

    Page markers stay in the stored markdown (offsets need them) but not in the chunk text.
    """
    text = strip_page_markers(span.text)
    return "\n\n".join(part for part in (span.section, span.context, text) if part)


def _suffix(source: str) -> str:
    dot = source.lower().rfind(".")
    return source.lower()[dot:] if dot >= 0 else ""


def check_cancel(cancel: CancelCheck | None) -> None:
    """Raise ``IngestCancelled`` when the caller has asked to stop."""
    if cancel is not None and cancel():
        raise IngestCancelled("ingestion was cancelled")


def report(progress: ProgressFn | None, event: IngestProgress) -> None:
    if progress is not None:
        progress(event)
