"""Runtime wiring for document RAG: builds the store, embedder and chunker once, lazily.

Nothing here runs at import time. The first search, ingest or the startup probe builds the
runtime; the Postgres engine is created then, not earlier. Retrievers are cheap and are built
per query from the RagConfig (``retrieve``).
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.config.runtime_config import embedding_config
from src.config.settings import settings
from src.rag import availability
from src.rag.core.format import format_passages
from src.rag.core.ingest import (
    CancelCheck,
    IngestResult,
    Parser,
    ParserUnavailable,
    ProgressFn,
    ingest_bytes,
    rechunk_document,
)
from src.rag.core.rerank import rerank_mode, retrieve_reranked
from src.rag.core.retrieval import build_retriever, plan_retrieval
from src.rag.core.types import Chunk, Chunker, DocumentSummary, RagConfig, Scope
from src.rag.telemetry import retrieval_span

PDF_OFF_MESSAGE = (
    "PDF parsing is not available with RAG_PARSER=text. Upload a .md or .txt file instead."
)

logger = logging.getLogger(__name__)


class RagUnavailable(RuntimeError):
    """The document store cannot be used: not configured, unreachable, or another profile."""


@dataclass(frozen=True)
class RagRuntime:
    store: Any
    embedder: Any  # None without an embedding model: keyword search only
    chunker: Chunker


_runtime: RagRuntime | None = None
_runtime_model: str = ""
_runtime_lock = threading.Lock()


def runtime() -> RagRuntime:
    """The shared runtime, built on first use. Raises ``RagUnavailable`` when it cannot be."""
    global _runtime, _runtime_model
    with _runtime_lock:
        # The embedding model can change in the Settings window while this process runs.
        model = embedding_config().model
        if _runtime is None or _runtime_model != model:
            _runtime = _build_runtime()
            _runtime_model = model
        return _runtime


def warm_in_background() -> threading.Thread:
    """Build the runtime on a daemon thread and return at once.

    The first build opens the store (table, indexes, pg_textsearch), about 7 s cold, which is
    longer than RAG_TOOL_TIMEOUT_S. The plugin's startup check calls this after the probe, so
    the first user search finds the runtime built or waits on the same lock, not a cold start.
    A failed build is logged and nothing is cached, so the next search or ingest tries again.
    """
    thread = threading.Thread(target=_warm, name="rag-warm", daemon=True)
    thread.start()
    return thread


def _warm() -> None:
    try:
        runtime()
    except RagUnavailable as exc:
        logger.warning("RAG store not warmed up, it will be retried on first use: %s", exc)
    except Exception:
        logger.exception("RAG store warm-up failed; it will be retried on first use")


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


def open_store(url: str, *, vector_size: int, embed_model: str) -> Any:
    """Open the chunk store. An index built for another profile raises ``RagUnavailable``."""
    from src.rag.plugins.pgstore import IndexProfileMismatch, PgChunkStore

    try:
        return PgChunkStore.open(
            url,
            vector_size=vector_size,
            embed_model=embed_model,
            pool_size=settings.rag_db_pool_size,
            max_overflow=settings.rag_db_max_overflow,
        )
    except IndexProfileMismatch as exc:
        raise RagUnavailable(str(exc)) from exc


def ingest_file(path: str | Path, scope: Scope) -> IngestResult:
    """Parse (PDF), chunk, embed and store one ``.md``, ``.txt`` or ``.pdf`` file."""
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
    is_pdf = source.lower().endswith(".pdf")
    try:
        return ingest_bytes(
            source=source,
            content=content,
            scope=scope,
            chunker=current.chunker,
            embedder=current.embedder,
            store=current.store,
            parser=pdf_parser() if is_pdf else None,
            progress=progress,
            cancel=cancel,
        )
    finally:
        availability.invalidate()


def rechunk_stored_document(ref: str) -> IngestResult:
    """Chunk a stored document again with the current RAG_CHUNKER, from its parsed markdown.

    ``ref`` is a document id or a source file name. No parser or VLM call is made. Raises
    ``ValueError`` when nothing or more than one document matches.
    """
    current = runtime()
    matches = current.store.find(ref)
    if not matches:
        raise ValueError(f"No stored document matches '{ref}'.")
    if len(matches) > 1:
        ids = "; ".join(f"{m.document_id} (scope {m.scope})" for m in matches)
        raise ValueError(f"'{ref}' matches {len(matches)} documents: {ids}. Use the document id.")
    return rechunk_document(
        matches[0].document_id,
        chunker=current.chunker,
        embedder=current.embedder,
        store=current.store,
    )


def estimate_content(source: str, content: bytes) -> dict[str, Any]:
    """Pages and VLM calls for a PDF (raises ``ParserUnavailable`` until a parser exists), or the
    chunk count for md and txt. Needs no store connection."""
    if source.lower().endswith(".pdf"):
        pages = pdf_parser().page_count(content)
        vlm_calls = pages if settings.rag_parser == "vlm" else 0
        return {"kind": "pdf", "pages": pages, "vlm_calls": vlm_calls, "chunks": None}
    text = content.decode("utf-8")
    chunker = _build_chunker()
    return {
        "kind": source.lower().rsplit(".", 1)[-1],
        "pages": None,
        "vlm_calls": 0,
        # The estimate never pays for the contextual notes: it counts the base chunks.
        "chunks": len(getattr(chunker, "base", chunker).split(text)),
    }


def list_documents() -> list[DocumentSummary]:
    return runtime().store.list_documents()


def delete_document(document_id: str) -> bool:
    try:
        return runtime().store.delete_document(document_id)
    finally:
        availability.invalidate()


def pdf_parser() -> Parser:
    """The PDF parser named by RAG_PARSER. Raises ``ParserUnavailable`` when PDFs are off."""
    if settings.rag_parser == "text":
        raise ParserUnavailable(PDF_OFF_MESSAGE)
    from src.rag.plugins.parsers import build_parser

    return build_parser(
        settings.rag_parser,
        model=settings.rag_parser_model,
        base_url=settings.rag_parser_base_url,
        concurrency=settings.rag_parser_concurrency,
        dpi=settings.rag_parser_dpi,
        timeout_s=settings.rag_parser_timeout_s,
    )


def build_chunker_named(name: str) -> Chunker:
    """The chunker ``name`` with the RAG_CHUNK_* and RAG_CONTEXT_* settings."""
    from src.rag.plugins.chunking import build_chunker, build_context_llm

    llm = None
    if name == "contextual":
        llm = build_context_llm(
            model=settings.rag_context_model,
            base_url=settings.rag_context_base_url,
            timeout_s=settings.rag_context_timeout_s,
        )
    return build_chunker(
        name,
        chunk_size=settings.rag_chunk_size,
        chunk_overlap=settings.rag_chunk_overlap,
        context_llm=llm,
        context_concurrency=settings.rag_context_concurrency,
    )


def _build_chunker() -> Chunker:
    return build_chunker_named(settings.rag_chunker)


def retrieve(query: str, config: RagConfig) -> tuple[list[Chunk], str]:
    """Run the retriever named by ``config.retriever``; return the chunks and the mode that ran.

    Without an embedder, dense and hybrid run as BM25 and the mode says so. With
    ``config.reranker`` set, a larger pool is reranked; a skipped reranker is named in the mode.
    """
    current = runtime()
    plan = plan_retrieval(config.retriever, has_embedder=current.embedder is not None)
    retriever = build_retriever(plan.arm, store=current.store, embedder=current.embedder)
    if config.reranker == "none":
        return retriever.retrieve(query, config), plan.mode

    from src.rag.plugins.rerankers import build_reranker

    outcome = retrieve_reranked(
        fetch=lambda top_k: retriever.retrieve(query, replace(config, top_k=top_k)),
        build=lambda: build_reranker(config.reranker),
        query=query,
        top_k=config.top_k,
        timeout_s=settings.rag_reranker_timeout_s,
    )
    return outcome.chunks, rerank_mode(plan.mode, config.reranker, outcome)


def search_passages(query: str) -> tuple[str, dict[str, Any]]:
    """Cited passages for ``query`` among the global documents, within the token budget.

    Every uploaded document is global (shared by all models), so the search never filters by a
    model. Returns the text the model reads and the structured result attached to its
    ToolMessage (``artifact``), which the history summary reads later. Each search is one
    Langfuse span.
    """
    config = RagConfig(
        scope=Scope.global_only(),
        top_k=settings.rag_top_k,
        retriever=settings.rag_retriever,
        rrf_k=settings.rag_rrf_k,
        reranker=settings.rag_reranker,
    )
    max_tokens = settings.rag_tool_max_tokens
    with retrieval_span(query, config, max_tokens) as span:
        chunks, mode = retrieve(query, config)
        formatted = format_passages(chunks, mode=mode, max_tokens=max_tokens)
        shown = chunks[: formatted.included]
        span.update(
            output={
                "mode": mode,
                "retrieved": len(chunks),
                "shown": formatted.included,
                "chunk_ids": [chunk.chunk_id for chunk in shown],
            }
        )
    artifact = {
        "query": query,
        "mode": mode,
        "passages": [
            {"number": number, "source": chunk.source, "chunk_id": chunk.chunk_id}
            for number, chunk in enumerate(shown, start=1)
        ],
    }
    return formatted.text, artifact


def _build_runtime() -> RagRuntime:
    url = settings.rag_database_url.strip()
    if not url:
        raise RagUnavailable("RAG_DATABASE_URL is not set.")
    from src.rag.plugins import embedding

    embedder = embedding.build_embedder()
    store = open_store(
        url,
        vector_size=settings.rag_embed_dim,
        embed_model=embedding_config().model,
    )
    chunker = _build_chunker()
    return RagRuntime(store=store, embedder=embedder, chunker=chunker)
