"""Re-chunk every stored document of one eval scope into another scope (no parser call).

usage (PYTHONPATH=backend, env as for rag-retrieval):
    rag_clone_scope.py SRC_SCOPE DST_SCOPE CHUNKER
(chunk size/overlap from RAG_CHUNK_* env)
"""

import sys
import time

import psycopg
from src.config.settings import settings
from src.rag import service
from src.rag.core.ingest import _store, document_id
from src.rag.retrieval_eval import scope_for

src, dst, chunker_name = sys.argv[1:4]
current = service.runtime()
chunker = service.build_chunker_named(chunker_name)
src_label = scope_for(src).storage_label
dst_label = scope_for(dst).storage_label

with psycopg.connect(settings.rag_database_url) as conn:
    rows = conn.execute(
        "SELECT document_id FROM rag_documents WHERE scope = %s ORDER BY source", (src_label,)
    ).fetchall()
start = time.time()
total = 0
for (doc,) in rows:
    record = current.store.get(doc)
    new_id = document_id(scope=dst_label, source=record.source, content=record.markdown.encode())
    result = _store(
        doc_id=new_id,
        source=record.source,
        scope_label=dst_label,
        markdown=record.markdown,
        parser_name=record.parser,
        chunker=chunker,
        embedder=current.embedder,
        store=current.store,
        progress=None,
        cancel=None,
    )
    total += result.chunks
    print(f"{record.source}: {result.chunks} chunks ({time.time() - start:.0f}s)", flush=True)
print("total", total, "size", settings.rag_chunk_size, "overlap", settings.rag_chunk_overlap)
