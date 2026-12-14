"""Postgres chunk store: every read and write is plain psycopg SQL, dense (pgvector HNSW), BM25
(pg_textsearch) and tsvector (built-in full-text search).

No async engine is used. ``langchain_postgres`` v2 runs asyncpg on a background event-loop thread,
and LangGraph's blocking-call detector (blockbuster, active under ``langgraph dev``) flags the
``os.getcwd`` inside asyncpg's connect there (ticket #258). The table keeps the schema that
``langchain_postgres`` created, so databases written by earlier versions still open.

Document records (the parsed markdown and the parser and chunker names) live in ``rag_documents``.
They are written in the same transaction as the chunks, so a document is either fully stored
with its markdown or not at all.

Every search applies a scope filter on the ``scope`` column; the retriever always passes
the labels of the call, so another model's documents cannot match. Heavy imports stay
inside the functions, so importing this module is cheap.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.rag.core.types import Chunk, DocumentRecord, DocumentSummary

TABLE_NAME = "rag_chunks"
# Same name as the index langchain_postgres created, so an existing table is found as is.
DENSE_INDEX = "rag_chunks_langchainvectorindex"
BM25_INDEX = "rag_chunks_bm25"
TSVECTOR_INDEX = "rag_chunks_tsv"
TEXT_CONFIG = "english"
# pgvector HNSW: scan candidates until k rows pass the scope filter (strict_order keeps the
# distance order). Needs pgvector 0.8 or newer (the rag-postgres image ships 0.8.x).
HNSW_EF_SEARCH = 40

# Both keyword engines match any query term and return the best first. `<@>` ranks every row,
# including rows with no query term (score 0), so the BM25 query first keeps only rows that match
# at least one word, the same OR tsquery the tsvector arm uses. A bound text parameter resolves to
# `text <@> text`, which pg_textsearch rejects; the query must be wrapped in `to_bm25query`.
# The table and text config are written out so the SQL is plain text.
_BM25_SQL = """
    SELECT chunk_id, content, scope, document_id, langchain_metadata
    FROM rag_chunks
    WHERE scope = ANY(%s)
      AND to_tsvector('english', content) @@ to_tsquery('english', %s)
    ORDER BY content <@> to_bm25query(%s, 'rag_chunks_bm25')
    LIMIT %s
"""
_TSVECTOR_SQL = """
    WITH q AS (SELECT to_tsquery('english', %s) AS query)
    SELECT c.chunk_id, c.content, c.scope, c.document_id, c.langchain_metadata
    FROM rag_chunks AS c, q
    WHERE c.scope = ANY(%s)
      AND to_tsvector('english', c.content) @@ q.query
    ORDER BY ts_rank_cd(to_tsvector('english', c.content), q.query) DESC
    LIMIT %s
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


class PgChunkStore:
    """Chunks and vectors in one table. Implements ``core.types.ChunkStore``."""

    def __init__(self, url: str) -> None:
        self._url = url

    @classmethod
    def open(cls, url: str, *, vector_size: int, embed_model: str) -> PgChunkStore:
        """Create the table and its indexes on first use; refuse an index of another profile.

        The keyword indexes and the documents table are (re)checked on every open, so a table
        created before they existed gets them too. The keyword indexes need pg_textsearch in
        ``shared_preload_libraries``.
        """
        import psycopg
        from psycopg import sql

        profile = _profile(embed_model, vector_size)
        with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            exists = conn.execute("SELECT to_regclass(%s)", (TABLE_NAME,)).fetchone()[0]
            if exists is not None:
                recorded = conn.execute(
                    "SELECT obj_description(to_regclass(%s), 'pg_class')", (TABLE_NAME,)
                ).fetchone()[0]
                if recorded != profile:
                    raise IndexProfileMismatch(
                        f"The RAG index profile is '{recorded}' but the settings give "
                        f"'{profile}'. Re-create the index or restore the setting."
                    )
            else:
                conn.execute(_create_table_sql(vector_size))
                conn.execute(
                    sql.SQL("COMMENT ON TABLE {} IS {}").format(
                        sql.Identifier(TABLE_NAME), sql.Literal(profile)
                    )
                )
            conn.execute(_DENSE_INDEX_SQL)
            for statement in keyword_index_statements():
                conn.execute(statement)
            conn.execute(_DOCUMENTS_DDL)
        return cls(url)

    def replace_document(self, document_id, chunks, vectors, record=None) -> None:
        """Delete the old chunks of ``document_id`` and insert the new ones in one transaction.

        The record (parsed markdown and switches) is written in the same transaction when given.
        The psycopg connection context commits on success and rolls back on any exception,
        so a failed insert keeps the previous copy instead of losing it.
        """
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            conn.execute(_DELETE_DOCUMENT_SQL, (document_id,))
            if chunks:
                rows = [_row(chunk, vector) for chunk, vector in zip(chunks, vectors, strict=True)]
                with conn.cursor() as cursor:
                    cursor.executemany(_INSERT_SQL, rows)
            if record is not None:
                conn.execute(_UPSERT_RECORD_SQL, _record_values(record))

    def get(self, document_id: str) -> DocumentRecord | None:
        records = self._records(" WHERE document_id = %s", (document_id,))
        return records[0] if records else None

    def find(self, ref: str) -> list[DocumentRecord]:
        return self._records(
            " WHERE document_id = %s OR source = %s ORDER BY source, scope", (ref, ref)
        )

    def _records(self, clause: str, params: tuple) -> list[DocumentRecord]:
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            rows = conn.execute(_SELECT_RECORDS + clause, params).fetchall()
        return [DocumentRecord(*row) for row in rows]

    def list_documents(self) -> list[DocumentSummary]:
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            rows = conn.execute(_LIST_DOCUMENTS_SQL).fetchall()
        return [
            DocumentSummary(document_id=doc, name=name or doc, scope=scope, chunks=int(count))
            for doc, scope, name, count in rows
        ]

    def delete_document(self, document_id: str) -> bool:
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            chunks = conn.execute(_DELETE_DOCUMENT_SQL, (document_id,))
            record = conn.execute(_DELETE_RECORD_SQL, (document_id,))
            return chunks.rowcount > 0 or record.rowcount > 0

    def dense_search(self, vector, labels, k) -> list[Chunk]:
        if not labels:
            raise ValueError("A search needs at least one scope label.")
        import psycopg

        with psycopg.connect(self._url, connect_timeout=5) as conn:
            for statement in _HNSW_SESSION_SQL:
                conn.execute(statement)
            rows = conn.execute(_DENSE_SQL, (list(labels), _vector_literal(vector), k)).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def keyword_search(self, query, labels, k, engine) -> list[Chunk]:
        if not labels:
            raise ValueError("A search needs at least one scope label.")
        if engine not in ("bm25", "tsvector"):
            raise ValueError(f"Unknown keyword engine: {engine}")
        import psycopg

        labels_list = list(labels)
        with psycopg.connect(self._url, connect_timeout=5) as conn:
            tsquery = _or_tsquery(query)
            if tsquery is None:
                return []
            if engine == "bm25":
                rows = conn.execute(_BM25_SQL, (labels_list, tsquery, query, k)).fetchall()
            else:
                rows = conn.execute(_TSVECTOR_SQL, (tsquery, labels_list, k)).fetchall()
        return [_row_to_chunk(row) for row in rows]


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
        f"embedding vector({int(vector_size)}) NOT NULL, "
        "scope TEXT NOT NULL, "
        "document_id TEXT NOT NULL, "
        "langchain_metadata JSON)"
    )


_DENSE_INDEX_SQL = (
    f"CREATE INDEX IF NOT EXISTS {DENSE_INDEX} ON {TABLE_NAME} "  # noqa: S608
    "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
)
# Cosine distance, nearest first. The scope filter is an exact match on the metadata column.
_DENSE_SQL = (
    "SELECT chunk_id, content, scope, document_id, langchain_metadata "  # noqa: S608
    f"FROM {TABLE_NAME} "
    "WHERE scope = ANY(%s) "
    "ORDER BY embedding <=> %s::vector "
    "LIMIT %s"
)
_DELETE_DOCUMENT_SQL = f"DELETE FROM {TABLE_NAME} WHERE document_id = %s"  # noqa: S608
_DOCUMENTS_DDL = (
    "CREATE TABLE IF NOT EXISTS rag_documents ("
    "document_id TEXT PRIMARY KEY, source TEXT NOT NULL, scope TEXT NOT NULL, "
    "parser TEXT NOT NULL, chunker TEXT NOT NULL, markdown TEXT NOT NULL, "
    "updated_at TIMESTAMPTZ NOT NULL DEFAULT now())"
)
_DELETE_RECORD_SQL = "DELETE FROM rag_documents WHERE document_id = %s"
_UPSERT_RECORD_SQL = (
    "INSERT INTO rag_documents (document_id, source, scope, parser, chunker, markdown) "
    "VALUES (%s, %s, %s, %s, %s, %s) "
    "ON CONFLICT (document_id) DO UPDATE SET source = EXCLUDED.source, scope = EXCLUDED.scope, "
    "parser = EXCLUDED.parser, chunker = EXCLUDED.chunker, markdown = EXCLUDED.markdown, "
    "updated_at = now()"
)
_SELECT_RECORDS = "SELECT document_id, source, scope, parser, chunker, markdown FROM rag_documents"
_INSERT_SQL = (
    f"INSERT INTO {TABLE_NAME} "  # noqa: S608
    "(chunk_id, content, embedding, scope, document_id, langchain_metadata) "
    "VALUES (%s, %s, %s::vector, %s, %s, %s::json)"
)
_LIST_DOCUMENTS_SQL = (
    "SELECT document_id, scope, MIN(langchain_metadata->>'source'), COUNT(*) "  # noqa: S608
    f"FROM {TABLE_NAME} GROUP BY document_id, scope "
    "ORDER BY MIN(langchain_metadata->>'source')"
)


def _vector_literal(vector: Any) -> str:
    """pgvector text form, ``[0.1,0.2]``, passed as a bound parameter cast to ``::vector``."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"


def _row(chunk: Chunk, vector: list[float]) -> tuple[str, str, str, str, str, str]:
    literal = _vector_literal(vector)
    extra = {
        "source": chunk.source,
        "start": chunk.start,
        "end": chunk.end,
        "section": chunk.section,
    }
    return (chunk.chunk_id, chunk.text, literal, chunk.scope, chunk.document_id, json.dumps(extra))


def _record_values(record: DocumentRecord) -> tuple[str, str, str, str, str, str]:
    return (
        record.document_id,
        record.source,
        record.scope,
        record.parser,
        record.chunker,
        record.markdown,
    )


def _row_to_chunk(row: tuple) -> Chunk:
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
