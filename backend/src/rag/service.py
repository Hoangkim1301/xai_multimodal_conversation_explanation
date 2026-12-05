"""Runtime wiring for document RAG: builds the store, embedder and chunker once, lazily.

Nothing here runs at import time. The first search, ingest or the startup probe builds the
runtime; the Postgres engine is created then, not earlier. Retrievers are cheap and are built
per query from the RagConfig (``retrieve``).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config.settings import settings
from src.rag.core.format import format_passages
from src.rag.core.ingest import CancelCheck, IngestResult, PdfParser, ProgressFn, ingest_bytes
from src.rag.core.retrieval import build_retriever, plan_retrieval
from src.rag.core.types import Chunk, Chunker, DocumentSummary, RagConfig, Scope


class RagUnavailable(RuntimeError):
    """The document store cannot be used: not configured, unreachable, or another profile."""


@dataclass(frozen=True)
class RagRuntime:
    store: Any
    embedder: Any  # None when RAG_EMBED_MODEL is empty: keyword search only, no ingest
    chunker: Chunker


_runtime: RagRuntime | None = None
_runtime_lock = threading.Lock()


def runtime() -> RagRuntime:
    """The shared runtime, built on first use. Raises ``RagUnavailable`` when it cannot be."""
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = _build_runtime()
        return _runtime


def probe(connect_timeout_s: int = 3) -> None:
    """Check once that the store answers and has pgvector. Raises ``RagUnavailable``.

    Used by the plugin's startup check. It opens a plain connection and does not create the
    engine, so a missing store costs one short connect attempt at startup and nothing per turn.
    """
    url = settings.rag_database_url.strip()
    if not url:
        raise RagUnavailable("RAG_DATABASE_URL is not set.")
    try:
        import psycopg
    except ImportError as exc:
        raise RagUnavailable("the RAG extra is not installed (pip install .[rag]).") from exc

    try:
        with psycopg.connect(url, connect_timeout=connect_timeout_s) as conn:
            # Available, not installed: the store creates the extension on first open.
            row = conn.execute(
                "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
            ).fetchone()
    except psycopg.Error as exc:
        raise RagUnavailable(f"document store is unreachable: {exc}") from exc
    if row is None:
        raise RagUnavailable("the pgvector extension is not available in the RAG database.")


def open_store(url: str, *, vector_size: int, embed_model: str, embedder: Any = None) -> Any:
    """Open the chunk store. An index built for another profile raises ``RagUnavailable``."""
    from src.rag.plugins.pgstore import IndexProfileMismatch, PgChunkStore

    try:
        return PgChunkStore.open(
            url,
            vector_size=vector_size,
            embed_model=embed_model,
            embedding_service=embedder,
        )
    except IndexProfileMismatch as exc:
        raise RagUnavailable(str(exc)) from exc


def ingest_file(path: str | Path, scope: Scope) -> IngestResult:
    """Chunk, embed and store one ``.md`` or ``.txt`` file under ``scope``."""
    file_path = Path(path)
    return ingest_content(file_path.name, file_path.read_bytes(), scope)


def ingest_content(
    source: str,
    content: bytes,
    scope: Scope,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelCheck | None = None,
) -> IngestResult:
    """The one ingest path: used by the CLI and by the upload job runner (``rag/jobs.py``)."""
    current = runtime()
    if current.embedder is None:
        raise RagUnavailable("Ingest needs an embedding model: set RAG_EMBED_MODEL.")
    return ingest_bytes(
        source=source,
        content=content,
        scope=scope,
        chunker=current.chunker,
        embedder=current.embedder,
        store=current.store,
        pdf_parser=pdf_parser(),
        progress=progress,
        cancel=cancel,
    )


def estimate_content(source: str, content: bytes) -> dict[str, Any]:
    """Pages and VLM calls for a PDF (raises ``ParserUnavailable`` until a parser exists), or the
    chunk count for md and txt. Needs no store connection."""
    if source.lower().endswith(".pdf"):
        pages = pdf_parser().page_count(content)
        return {"kind": "pdf", "pages": pages, "vlm_calls": pages, "chunks": None}
    text = content.decode("utf-8")
    return {
        "kind": source.lower().rsplit(".", 1)[-1],
        "pages": None,
        "vlm_calls": 0,
        "chunks": len(_build_chunker().split(text)),
    }


def list_documents() -> list[DocumentSummary]:
    return runtime().store.list_documents()


def delete_document(document_id: str) -> bool:
    return runtime().store.delete_document(document_id)


def pdf_parser() -> PdfParser:
    """The PDF parser hook. Ticket #248 replaces the unavailable stub here."""
    from src.rag.plugins.pdf import UnavailablePdfParser

    return UnavailablePdfParser()


def _build_chunker() -> Chunker:
    from src.rag.plugins.chunking import FixedChunker

    return FixedChunker(
        chunk_size=settings.rag_chunk_size, chunk_overlap=settings.rag_chunk_overlap
    )


def retrieve(query: str, config: RagConfig) -> tuple[list[Chunk], str]:
    """Run the retriever named by ``config.retriever``; return the chunks and the mode that ran.

    Without an embedder, dense and hybrid run as BM25 and the mode says so.
    """
    current = runtime()
    plan = plan_retrieval(config.retriever, has_embedder=current.embedder is not None)
    retriever = build_retriever(plan.arm, store=current.store, embedder=current.embedder)
    return retriever.retrieve(query, config), plan.mode


def search_passages(query: str, model_id: str | None) -> str:
    """Formatted, cited passages for ``query`` in the scope of ``model_id``."""
    config = RagConfig(
        scope=Scope.for_model(model_id),
        top_k=settings.rag_top_k,
        retriever=settings.rag_retriever,
        rrf_k=settings.rag_rrf_k,
    )
    chunks, mode = retrieve(query, config)
    return format_passages(chunks, mode=mode, max_chars=settings.rag_tool_max_chars)


def _build_runtime() -> RagRuntime:
    url = settings.rag_database_url.strip()
    if not url:
        raise RagUnavailable("RAG_DATABASE_URL is not set.")
    from src.rag.plugins import embedding

    embedder = embedding.build_embedder()
    store = open_store(
        url,
        vector_size=settings.rag_embed_dim,
        embed_model=settings.rag_embed_model.strip(),
        embedder=embedder if embedder is not None else embedding.NoEmbedder(),
    )
    chunker = _build_chunker()
    return RagRuntime(store=store, embedder=embedder, chunker=chunker)
