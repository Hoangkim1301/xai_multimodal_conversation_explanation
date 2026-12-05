"""Retrieval evaluation entry: retrieve without an agent, and ingest one eval corpus per scope.

``langfuse_eval`` never imports backend code. It uses this module through the command line:

* ``python -m src.rag.retrieval_eval serve``: one JSON request per stdin line, one JSON reply per
  stdout line. Each request names the scope, retriever, reranker and top_k of one call, so one
  process serves a whole run. Logs go to stderr.
* ``python -m src.rag.retrieval_eval ingest DIR --scope S --parser P --chunker C``: ingests the
  .md, .txt and .pdf files of DIR under scope S. A configuration is its own scope (for example
  ``eval-text-structure``). A file already stored under that scope and parser is re-chunked from
  its stored markdown, and a file already stored with the same chunker is skipped, so no parser
  or VLM call is made for it. Writes a JSON manifest (ingest time, chunks, index size).

The pure helpers take their store, retriever and parser as arguments; only ``main`` wires the
runtime.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.rag.core.ingest import (
    SUPPORTED_SUFFIXES,
    IngestProgress,
    Parser,
    ProgressFn,
    ingest_bytes,
    rechunk_document,
)
from src.rag.core.pages import page_range
from src.rag.core.types import (
    GLOBAL_LABEL,
    Chunk,
    Chunker,
    ChunkStore,
    DocumentRecord,
    Embedder,
    RagConfig,
    Scope,
)

Retrieve = Callable[[str, RagConfig], tuple[list[Chunk], str]]
DocumentLookup = Callable[[str], DocumentRecord | None]


def scope_for(label: str) -> Scope:
    """``global`` is the global scope; any other label is a model scope (an eval configuration)."""
    return Scope.global_only() if label == GLOBAL_LABEL else Scope.for_model(label)


def config_for(request: Mapping[str, Any]) -> RagConfig:
    return RagConfig(
        scope=scope_for(str(request.get("scope", GLOBAL_LABEL))),
        top_k=int(request.get("top_k", 10)),
        retriever=str(request.get("retriever", "dense")),
        rrf_k=int(request.get("rrf_k", 60)),
        reranker=str(request.get("reranker", "none")),
    )


def chunk_payload(chunk: Chunk, markdown: str | None) -> dict[str, Any]:
    """What the evaluator needs about one returned chunk. Pages are None without markers."""
    pages = page_range(markdown, chunk.start, chunk.end) if markdown is not None else None
    return {
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "source": chunk.source,
        "scope": chunk.scope,
        "section": chunk.section,
        "page_start": pages[0] if pages else None,
        "page_end": pages[1] if pages else None,
    }


def answer(
    request: Mapping[str, Any], *, retrieve: Retrieve, document: DocumentLookup
) -> dict[str, Any]:
    """Run one retrieval; the latency covers the retriever call only (not the page lookup)."""
    config = config_for(request)
    started = time.perf_counter()
    chunks, mode = retrieve(str(request["query"]), config)
    latency_ms = (time.perf_counter() - started) * 1000
    markdown_by_document: dict[str, str | None] = {}
    payload = []
    for chunk in chunks:
        if chunk.document_id not in markdown_by_document:
            record = document(chunk.document_id)
            markdown_by_document[chunk.document_id] = record.markdown if record else None
        payload.append(chunk_payload(chunk, markdown_by_document[chunk.document_id]))
    return {
        "chunks": payload,
        "mode": mode,
        "latency_ms": round(latency_ms, 3),
        "allowed_scopes": list(config.scope.labels()),
    }


def serve(
    lines: Iterable[str],
    write: Callable[[str], None],
    *,
    retrieve: Retrieve,
    document: DocumentLookup,
) -> None:
    """Answer each request line with one reply line. A failing request gets an error reply."""
    for line in lines:
        if not line.strip():
            continue
        try:
            reply = answer(json.loads(line), retrieve=retrieve, document=document)
        except Exception as exc:  # the reply carries the error; the next request still runs
            reply = {"error": f"{type(exc).__name__}: {exc}"}
        write(json.dumps(reply) + "\n")


@dataclass(frozen=True)
class CorpusIngest:
    """What one ``ingest_directory`` call did."""

    scope: str
    parser: str
    chunker: str
    documents: int
    skipped: int
    reparsed: int
    rechunked: int
    chunks: int
    vlm_calls: int
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def ingest_directory(
    directory: Path,
    *,
    scope_label: str,
    parser_name: str,
    chunker_name: str,
    store: ChunkStore,
    embedder: Embedder,
    chunker: Chunker,
    parser_for: Callable[[str], Parser | None],
    progress: ProgressFn | None = None,
) -> CorpusIngest:
    """Ingest every supported file of ``directory`` under one scope, reusing stored markdown.

    ``parser_for(name)`` returns the PDF parser (or None for ``text``). Stored documents of the
    same scope and parser are re-chunked only when the chunker changed; the same chunker is a skip.
    """
    scope = scope_for(scope_label)
    started = time.perf_counter()
    counts = {"documents": 0, "skipped": 0, "reparsed": 0, "rechunked": 0, "chunks": 0, "vlm": 0}
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        content = path.read_bytes()
        stored = [
            record
            for record in store.find(path.name)
            if record.scope == scope.storage_label and record.parser == parser_name
        ]
        counts["documents"] += 1
        if stored and stored[0].chunker == chunker.name:
            counts["skipped"] += 1
            continue
        if stored:
            result = rechunk_document(
                stored[0].document_id, chunker=chunker, embedder=embedder, store=store
            )
            counts["rechunked"] += 1
        else:
            parser = parser_for(parser_name) if path.suffix.lower() == ".pdf" else None
            if parser is not None and parser_name == "vlm":
                counts["vlm"] += parser.page_count(content)
            result = ingest_bytes(
                source=path.name,
                content=content,
                scope=scope,
                chunker=chunker,
                embedder=embedder,
                store=store,
                parser=parser,
                progress=progress,
            )
            counts["reparsed"] += 1
        counts["chunks"] += result.chunks
    return CorpusIngest(
        scope=scope.storage_label,
        parser=parser_name,
        chunker=chunker.name,
        documents=counts["documents"],
        skipped=counts["skipped"],
        reparsed=counts["reparsed"],
        rechunked=counts["rechunked"],
        chunks=counts["chunks"],
        vlm_calls=counts["vlm"],
        seconds=round(time.perf_counter() - started, 3),
    )


def _serve_main() -> int:
    from src.rag import service

    def write(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    serve(
        sys.stdin,
        write,
        retrieve=service.retrieve,
        document=lambda document_id: service.runtime().store.get(document_id),
    )
    return 0


def _ingest_main(args: argparse.Namespace) -> int:
    from src.config.settings import settings
    from src.rag import service
    from src.rag.plugins.chunking import build_chunker
    from src.rag.plugins.parsers import build_parser

    current = service.runtime()
    if current.embedder is None:
        print("error: ingest needs an embedding model (RAG_EMBED_MODEL)", file=sys.stderr)
        return 1
    chunker = build_chunker(
        args.chunker, chunk_size=settings.rag_chunk_size, chunk_overlap=settings.rag_chunk_overlap
    )

    def parser_for(name: str) -> Parser:
        return build_parser(
            name,
            model=settings.rag_parser_model,
            base_url=settings.rag_parser_base_url,
            concurrency=settings.rag_parser_concurrency,
            dpi=settings.rag_parser_dpi,
            timeout_s=settings.rag_parser_timeout_s,
        )

    def log_progress(event: IngestProgress) -> None:
        # One stderr line per parsed page (VLM pages take about a minute each) or per stage.
        stamp = time.strftime("%H:%M:%S")
        print(
            f"[{stamp}] {event.stage} pages {event.pages_done}/{event.pages_total} "
            f"chunks {event.chunks_done}/{event.chunks_total}",
            file=sys.stderr,
            flush=True,
        )

    result = ingest_directory(
        args.directory,
        scope_label=args.scope,
        parser_name=args.parser,
        chunker_name=args.chunker,
        store=current.store,
        embedder=current.embedder,
        chunker=chunker,
        parser_for=parser_for,
        progress=log_progress,
    )
    manifest = {**result.as_dict(), **_scope_index_size(settings.rag_database_url, result.scope)}
    manifest["embed_dim"] = settings.rag_embed_dim
    manifest["chunk_size"] = settings.rag_chunk_size
    manifest["chunk_overlap"] = settings.rag_chunk_overlap
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))
    return 0


def _scope_index_size(url: str, scope: str) -> dict[str, int]:
    """Rows and text bytes of one scope, and the whole table's size on disk (every scope)."""
    import psycopg

    with psycopg.connect(url, connect_timeout=5) as conn:
        rows, text_bytes = conn.execute(
            "SELECT count(*), coalesce(sum(octet_length(content)), 0) "
            "FROM rag_chunks WHERE scope = %s",
            (scope,),
        ).fetchone()
        table_bytes = conn.execute("SELECT pg_total_relation_size('rag_chunks')").fetchone()[0]
    return {
        "scope_rows": int(rows),
        "scope_text_bytes": int(text_bytes),
        "table_bytes": int(table_bytes),
    }


def export_documents(url: str, scope_label: str, out_dir: Path) -> list[Path]:
    """Write the stored markdown of every document of one scope as ``<stem>.md`` in ``out_dir``.

    Used to author retrieval questions from the parse that the index was built from.
    """
    import psycopg

    scope = scope_for(scope_label).storage_label
    with psycopg.connect(url, connect_timeout=5) as conn:
        rows = conn.execute(
            "SELECT source, markdown FROM rag_documents WHERE scope = %s ORDER BY source",
            (scope,),
        ).fetchall()
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for source, markdown in rows:
        target = out_dir / f"{Path(source).stem}.md"
        target.write_text(markdown, encoding="utf-8")
        written.append(target)
    return written


def _export_main(args: argparse.Namespace) -> int:
    from src.config.settings import settings

    written = export_documents(settings.rag_database_url, args.scope, args.out_dir)
    print(json.dumps({"documents": len(written), "out_dir": str(args.out_dir)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.rag.retrieval_eval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="Answer JSON retrieval requests on stdin, one per line.")
    export = commands.add_parser("export", help="Write the stored markdown of one scope.")
    export.add_argument(
        "--scope", required=True, help="Eval scope, for example eval-vlm-structure."
    )
    export.add_argument("--out-dir", required=True, type=Path)
    ingest = commands.add_parser("ingest", help="Ingest a corpus directory under one scope.")
    ingest.add_argument("directory", type=Path)
    ingest.add_argument(
        "--scope", required=True, help="Eval scope, for example eval-text-structure."
    )
    ingest.add_argument("--parser", required=True, choices=["vlm", "pdfplumber", "text"])
    ingest.add_argument("--chunker", required=True, choices=["fixed", "structure"])
    ingest.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "serve":
        return _serve_main()
    if args.command == "export":
        return _export_main(args)
    return _ingest_main(args)


if __name__ == "__main__":
    sys.exit(main())
