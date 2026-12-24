"""Postgres chunk store on SQLAlchemy Core: a synchronous, pooled engine, ``text()`` statements and
``connection.execute``. The driver is psycopg 3 (``postgresql+psycopg://``).

Dense (pgvector HNSW), BM25 (pg_textsearch) and tsvector (built-in full-text search) all live in
one table.

No async engine is used. ``langchain_postgres`` v2 ran asyncpg on a background event-loop thread,
and LangGraph's blocking-call detector (blockbuster, active under ``langgraph dev``) rejected the
``os.getcwd`` call inside asyncpg's connect there (ticket #258). A sync engine runs no loop of its
own, so that path does not exist. The table keeps the schema that ``langchain_postgres`` created,
so databases written by earlier versions still open.

The engine is created once per store and keeps a pool (``pool_size`` plus ``max_overflow``), so a
search reuses a connection instead of opening one. Open checks use SQLAlchemy's inspector.

Document records (the parsed markdown and the parser and chunker names) live in ``rag_documents``.
They are written in the same transaction as the chunks, so a document is either fully stored
with its markdown or not at all.

Every search applies a scope filter on the ``scope`` column; the retriever always passes
the labels of the call, so another model's documents cannot match.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from src.rag.core.types import Chunk, DocumentRecord, DocumentSummary

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine

TABLE_NAME = "rag_chunks"
# Same name as the index langchain_postgres created, so an existing table is found as is.
DENSE_INDEX = "rag_chunks_langchainvectorindex"
BM25_INDEX = "rag_chunks_bm25"
TSVECTOR_INDEX = "rag_chunks_tsv"
TEXT_CONFIG = "english"
# pgvector HNSW: scan candidates until k rows pass the scope filter (strict_order keeps the
# distance order). Needs pgvector 0.8 or newer (the rag-postgres image ships 0.8.x).
HNSW_EF_SEARCH = 40
DEFAULT_POOL_SIZE = 5
DEFAULT_MAX_OVERFLOW = 5
# Seconds a search waits for a free pooled connection. Keep it below RAG_TOOL_TIMEOUT_S (10).
POOL_TIMEOUT_S = 5
CONNECT_TIMEOUT_S = 5
# Recycle connections so a server restart or a dropped link is replaced within half an hour.
POOL_RECYCLE_S = 1800

# Both keyword engines match any query term and return the best first. `<@>` ranks every row,
# including rows with no query term (score 0), so the BM25 query first keeps only rows that match
# at least one word, the same OR tsquery the tsvector arm uses. A bound text parameter resolves to
# `text <@> text`, which pg_textsearch rejects; the query must be wrapped in `to_bm25query`.
# Statements are plain strings; each one is wrapped in `text()` when it runs.
_BM25_SQL = """
    SELECT chunk_id, content, scope, document_id, langchain_metadata
    FROM rag_chunks
    WHERE scope = ANY(:labels)
      AND to_tsvector('english', content) @@ to_tsquery('english', :tsquery)
    ORDER BY content <@> to_bm25query(:query, 'rag_chunks_bm25')
    LIMIT :k
"""
_TSVECTOR_SQL = """
    WITH q AS (SELECT to_tsquery('english', :tsquery) AS query)
    SELECT c.chunk_id, c.content, c.scope, c.document_id, c.langchain_metadata
    FROM rag_chunks AS c, q
    WHERE c.scope = ANY(:labels)
      AND to_tsvector('english', c.content) @@ q.query
    ORDER BY ts_rank_cd(to_tsvector('english', c.content), q.query) DESC
    LIMIT :k
"""


class IndexProfileMismatch(RuntimeError):
    """The index was built with another embedding model or dimension. Refuse to mix them."""


# A model-scoped HNSW search without iterative scan can return fewer rows than exist, because
# pgvector applies the WHERE clause after one ef_search candidate set. These run in the search
# transaction (SET LOCAL), so they do not leak to other queries on the connection.
_HNSW_SESSION_SQL = (
    f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}",
    "SET LOCAL hnsw.iterative_scan = strict_order",
)


def _profile(embed_model: str, vector_size: int) -> str:
    return f"embed_model={embed_model};dim={vector_size}"


def keyword_index_statements() -> list[str]:
    """DDL for the keyword indexes. ``IF NOT EXISTS`` makes it safe on every open."""
    return [
        "CREATE EXTENSION IF NOT EXISTS pg_textsearch",
        f"CREATE INDEX IF NOT EXISTS {BM25_INDEX} ON {TABLE_NAME} USING bm25 (content) "
        f"WITH (text_config='{TEXT_CONFIG}')",
        f"CREATE INDEX IF NOT EXISTS {TSVECTOR_INDEX} ON {TABLE_NAME} "
        f"USING GIN (to_tsvector('{TEXT_CONFIG}', content))",
    ]


def _or_tsquery(query: str) -> str | None:
    """``'term' | 'term'``: any word matches, as BM25 does. ``None`` when the query has no words."""
    terms = list(dict.fromkeys(re.findall(r"\w+", query.lower())))
    if not terms:
        return None
    return " | ".join(f"'{term}'" for term in terms)


def _sync_url(url: str) -> str:
    """Use the psycopg 3 driver. A plain ``postgresql://`` URL would pick psycopg2."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]
    return url


def create_store_engine(url: str, *, pool_size: int, max_overflow: int) -> Engine:
    """A synchronous engine with a bounded pool. One per store; it is shared by every search."""
    from sqlalchemy import create_engine

    return create_engine(
        _sync_url(url),
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=POOL_TIMEOUT_S,
        pool_pre_ping=True,
        pool_recycle=POOL_RECYCLE_S,
        connect_args={"connect_timeout": CONNECT_TIMEOUT_S},
    )


def _quote(value: str) -> str:
    """A SQL string literal. ``COMMENT ON`` takes no bind parameters, so quote the value here."""
    return "'" + value.replace("'", "''") + "'"


class PgChunkStore:
    """Chunks and vectors in one table. Implements ``core.types.ChunkStore``."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    @classmethod
    def open(
        cls,
        url: str,
        *,
        vector_size: int,
        embed_model: str,
        pool_size: int = DEFAULT_POOL_SIZE,
        max_overflow: int = DEFAULT_MAX_OVERFLOW,
    ) -> PgChunkStore:
        """Create the table and its indexes on first use; refuse an index of another profile.

        The keyword indexes and the documents table are (re)checked on every open, so a table
        created before they existed gets them too. The keyword indexes need pg_textsearch in
        ``shared_preload_libraries``. The table, the index and the profile are checked with
        SQLAlchemy's inspector, on the same connection and transaction as the DDL.
        """
        from sqlalchemy import inspect, text

        profile = _profile(embed_model, vector_size)
        engine = create_store_engine(url, pool_size=pool_size, max_overflow=max_overflow)
        try:
            with engine.begin() as conn:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                inspector = inspect(conn)
                if inspector.has_table(TABLE_NAME):
                    recorded = inspector.get_table_comment(TABLE_NAME).get("text")
                    # Keyword only (no model) reads no vector, so any index will do. An index
                    # that holds no vector yet takes the profile of the model now in use.
                    if embed_model and recorded != profile:
                        same_size = str(recorded).endswith(f";dim={vector_size}")
                        if not same_size or conn.execute(text(_HAS_VECTORS_SQL)).first():
                            raise IndexProfileMismatch(
                                f"The RAG index profile is '{recorded}' but the settings give "
                                f"'{profile}'. Delete the documents, then change the model."
                            )
                        conn.exec_driver_sql(f"COMMENT ON TABLE {TABLE_NAME} IS {_quote(profile)}")
                    conn.execute(text(_NULLABLE_VECTOR_SQL))
                else:
                    conn.execute(text(_create_table_sql(vector_size)))
                    conn.exec_driver_sql(f"COMMENT ON TABLE {TABLE_NAME} IS {_quote(profile)}")
                conn.execute(text(_DENSE_INDEX_SQL))
                for statement in keyword_index_statements():
                    conn.execute(text(statement))
                conn.execute(text(_DOCUMENTS_DDL))
        except Exception:
            engine.dispose()
            raise
        return cls(engine)

    def dispose(self) -> None:
        """Close the pooled connections. Searches after this open new ones."""
        self._engine.dispose()

    def replace_document(self, document_id, chunks, vectors, record=None) -> None:
        """Delete the old chunks of ``document_id`` and insert the new ones in one transaction.

        The record (parsed markdown and switches) is written in the same transaction when given.
        ``engine.begin()`` commits on success and rolls back on any exception, so a failed insert
        keeps the previous copy instead of losing it.
        """
        from sqlalchemy import text

        with self._engine.begin() as conn:
            conn.execute(text(_DELETE_DOCUMENT_SQL), {"document_id": document_id})
            if chunks:
                rows = [_row(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)]
                conn.execute(text(_INSERT_SQL), rows)
            if record is not None:
                conn.execute(text(_UPSERT_RECORD_SQL), _record_values(record))

    def get(self, document_id: str) -> DocumentRecord | None:
        records = self._records(" WHERE document_id = :ref", {"ref": document_id})
        return records[0] if records else None

    def find(self, ref: str) -> list[DocumentRecord]:
        return self._records(
            " WHERE document_id = :ref OR source = :ref ORDER BY source, scope", {"ref": ref}
        )

    def _records(self, clause: str, params: dict[str, Any]) -> list[DocumentRecord]:
        from sqlalchemy import text

        with self._engine.connect() as conn:
            rows = conn.execute(text(_SELECT_RECORDS + clause), params).all()
        return [DocumentRecord(*row) for row in rows]

    def list_documents(self) -> list[DocumentSummary]:
        from sqlalchemy import text

        with self._engine.connect() as conn:
            rows = conn.execute(text(_LIST_DOCUMENTS_SQL)).all()
        return [
            DocumentSummary(document_id=doc, name=name or doc, scope=scope, chunks=int(count))
            for doc, scope, name, count in rows
        ]

    def delete_document(self, document_id: str) -> bool:
        from sqlalchemy import text

        with self._engine.begin() as conn:
            chunks = conn.execute(text(_DELETE_DOCUMENT_SQL), {"document_id": document_id})
            record = conn.execute(text(_DELETE_RECORD_SQL), {"document_id": document_id})
            return chunks.rowcount > 0 or record.rowcount > 0

    def dense_search(self, vector, labels, k) -> list[Chunk]:
        if not labels:
            raise ValueError("A search needs at least one scope label.")
        from sqlalchemy import text

        params = {"labels": list(labels), "vector": _vector_literal(vector), "k": k}
        with self._engine.connect() as conn:
            _run_search_session(conn)
            rows = conn.execute(text(_DENSE_SQL), params).all()
        return [_row_to_chunk(row) for row in rows]

    def keyword_search(self, query, labels, k, engine) -> list[Chunk]:
        if not labels:
            raise ValueError("A search needs at least one scope label.")
        if engine not in ("bm25", "tsvector"):
            raise ValueError(f"Unknown keyword engine: {engine}")
        tsquery = _or_tsquery(query)
        if tsquery is None:
            return []
        from sqlalchemy import text

        with self._engine.connect() as conn:
            if engine == "bm25":
                params = {"labels": list(labels), "tsquery": tsquery, "query": query, "k": k}
                rows = conn.execute(text(_BM25_SQL), params).all()
            else:
                params = {"labels": list(labels), "tsquery": tsquery, "k": k}
                rows = conn.execute(text(_TSVECTOR_SQL), params).all()
        return [_row_to_chunk(row) for row in rows]


def _run_search_session(conn: Connection) -> None:
    from sqlalchemy import text

    for statement in _HNSW_SESSION_SQL:
        conn.execute(text(statement))


# The table has the columns langchain_postgres' init_vectorstore_table created: chunk_id (primary
# key), content, embedding, the metadata columns scope and document_id, and langchain_metadata
# (JSON) for the remaining fields (source, start, end). Keep this exact shape: old databases use it.
# The index name and HNSW options match that library too (cosine distance, m 16, ef 64).
# TABLE_NAME and the index names are module constants, never user input.
def _create_table_sql(vector_size: int) -> str:
    return (
        f"CREATE TABLE IF NOT EXISTS {TABLE_NAME} ("  # noqa: S608
        "chunk_id TEXT PRIMARY KEY, "
        "content TEXT NOT NULL, "
        f"embedding vector({int(vector_size)}), "
        "scope TEXT NOT NULL, "
        "document_id TEXT NOT NULL, "
        "langchain_metadata JSON)"
    )


# Tables made before keyword-only ingest required a vector.
_NULLABLE_VECTOR_SQL = f"ALTER TABLE {TABLE_NAME} ALTER COLUMN embedding DROP NOT NULL"
_HAS_VECTORS_SQL = f"SELECT 1 FROM {TABLE_NAME} WHERE embedding IS NOT NULL LIMIT 1"  # noqa: S608
_DENSE_INDEX_SQL = (
    f"CREATE INDEX IF NOT EXISTS {DENSE_INDEX} ON {TABLE_NAME} "  # noqa: S608
    "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
)
# Cosine distance, nearest first. The scope filter is an exact match on the metadata column.
# CAST(... AS ...) instead of `::`: in text(), `:name::type` is read as a bind parameter.
_DENSE_SQL = (
    "SELECT chunk_id, content, scope, document_id, langchain_metadata "  # noqa: S608
    f"FROM {TABLE_NAME} "
    "WHERE scope = ANY(:labels) AND embedding IS NOT NULL "
    "ORDER BY embedding <=> CAST(:vector AS vector) "
    "LIMIT :k"
)
_DELETE_DOCUMENT_SQL = f"DELETE FROM {TABLE_NAME} WHERE document_id = :document_id"  # noqa: S608
_DOCUMENTS_DDL = (
    "CREATE TABLE IF NOT EXISTS rag_documents ("
    "document_id TEXT PRIMARY KEY, source TEXT NOT NULL, scope TEXT NOT NULL, "
    "parser TEXT NOT NULL, chunker TEXT NOT NULL, markdown TEXT NOT NULL, "
    "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)
_DELETE_RECORD_SQL = "DELETE FROM rag_documents WHERE document_id = :document_id"
_UPSERT_RECORD_SQL = (
    "INSERT INTO rag_documents (document_id, source, scope, parser, chunker, markdown) "
    "VALUES (:document_id, :source, :scope, :parser, :chunker, :markdown) "
    "ON CONFLICT (document_id) DO UPDATE SET source = EXCLUDED.source, scope = EXCLUDED.scope, "
    "parser = EXCLUDED.parser, chunker = EXCLUDED.chunker, markdown = EXCLUDED.markdown, "
    "updated_at = now()"
)
_SELECT_RECORDS = "SELECT document_id, source, scope, parser, chunker, markdown FROM rag_documents"
_INSERT_SQL = (
    f"INSERT INTO {TABLE_NAME} "  # noqa: S608
    "(chunk_id, content, embedding, scope, document_id, langchain_metadata) "
    "VALUES (:chunk_id, :content, CAST(:embedding AS vector), :scope, :document_id, "
    "CAST(:metadata AS json))"
)
_LIST_DOCUMENTS_SQL = (
    "SELECT document_id, scope, MIN(langchain_metadata->>'source'), COUNT(*) "  # noqa: S608
    f"FROM {TABLE_NAME} GROUP BY document_id, scope "
    "ORDER BY MIN(langchain_metadata->>'source')"
)


def _vector_literal(vector: Any) -> str:
    """pgvector text form, ``[0.1,0.2]``, bound as a parameter and cast to ``vector`` in SQL."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def _row(chunk: Chunk, vector: list[float]) -> dict[str, str]:
    extra = {
        "source": chunk.source,
        "start": chunk.start,
        "end": chunk.end,
        "section": chunk.section,
    }
    return {
        "chunk_id": chunk.chunk_id,
        "content": chunk.text,
        "embedding": None if vector is None else _vector_literal(vector),
        "scope": chunk.scope,
        "document_id": chunk.document_id,
        "metadata": json.dumps(extra),
    }


def _record_values(record: DocumentRecord) -> dict[str, str]:
    return {
        "document_id": record.document_id,
        "source": record.source,
        "scope": record.scope,
        "parser": record.parser,
        "chunker": record.chunker,
        "markdown": record.markdown,
    }


def _row_to_chunk(row: Any) -> Chunk:
    """A row of the dense and keyword queries: chunk_id, content, scope, document_id, metadata."""
    chunk_id, content, scope, document_id, metadata = row
    meta = metadata or {}
    return Chunk(
        chunk_id=str(chunk_id),
        document_id=str(document_id),
        text=str(content),
        source=str(meta["source"]),
        scope=str(scope),
        start=int(meta["start"]),
        end=int(meta["end"]),
        section=str(meta.get("section", "")),
    )
