"""Postgres chunk store: dense search through ``langchain_postgres`` v2 (``PGVectorStore``) and
keyword search (BM25 from pg_textsearch, tsvector from built-in full-text search) in our own SQL.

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
from dataclasses import dataclass
from typing import Any

from langchain_postgres.v2.indexes import QueryOptions

from src.rag.core.types import Chunk, DocumentRecord, DocumentSummary

TABLE_NAME = "rag_chunks"
BM25_INDEX = "rag_chunks_bm25"
TSVECTOR_INDEX = "rag_chunks_tsv"
TEXT_CONFIG = "english"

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


@dataclass
class FilteredHnswQueryOptions(QueryOptions):
    """HNSW search that keeps scanning until ``k`` rows pass the scope filter.

    Without ``iterative_scan`` pgvector applies the WHERE clause after a single ``ef_search``
    candidate set, so a model-scoped search can return fewer passages than exist when other
    scopes fill the table. Needs pgvector 0.8 or newer (the rag-postgres image ships 0.8.x).
    """

    ef_search: int = 40

    def to_parameter(self) -> list[str]:
        return [f"hnsw.ef_search = {self.ef_search}", "hnsw.iterative_scan = strict_order"]

    def to_string(self) -> str:
        return ", ".join(self.to_parameter())


class IndexProfileMismatch(RuntimeError):
    """The index was built with another embedding model or dimension. Refuse to mix them."""


def _async_url(url: str) -> str:
    """The async (asyncpg) form of a ``postgresql://`` URL, which the library requires."""
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+asyncpg://" + url[len(prefix) :]
    return url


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

    def __init__(self, vector_store: Any, url: str) -> None:
        self._store = vector_store
        # Writes and admin queries use their own psycopg connection, one transaction each.
        # The PGVectorStore is used for dense search only.
        self._url = url

    @classmethod
    def open(
        cls,
        url: str,
        *,
        vector_size: int,
        embed_model: str,
        embedding_service: Any = None,
    ) -> PgChunkStore:
        """Create the table and its indexes on first use; refuse an index of another profile.

        The keyword indexes are (re)checked on every open, so a table created before they existed
        gets them too. Their creation needs pg_textsearch in ``shared_preload_libraries``.
        """
        import psycopg
        from langchain_postgres.v2.engine import Column, PGEngine
        from langchain_postgres.v2.indexes import HNSWIndex
        from langchain_postgres.v2.vectorstores import PGVectorStore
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

        engine = PGEngine.from_connection_string(_async_url(url))
        if exists is None:
            engine.init_vectorstore_table(
                TABLE_NAME,
                vector_size,
                metadata_columns=[
                    Column("scope", "TEXT", nullable=False),
                    Column("document_id", "TEXT", nullable=False),
                ],
                id_column=Column("chunk_id", "TEXT", nullable=False),
            )
            with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
                conn.execute(
                    sql.SQL("COMMENT ON TABLE {} IS {}").format(
                        sql.Identifier(TABLE_NAME), sql.Literal(profile)
                    )
                )

        vector_store = PGVectorStore.create_sync(
            engine,
            embedding_service=embedding_service,
            table_name=TABLE_NAME,
            metadata_columns=["scope", "document_id"],
            id_column="chunk_id",
            index_query_options=FilteredHnswQueryOptions(),
        )
        if not vector_store.is_valid_index():
            vector_store.apply_vector_index(HNSWIndex())
        with psycopg.connect(url, autocommit=True, connect_timeout=5) as conn:
            for statement in keyword_index_statements():
                conn.execute(statement)
            conn.execute(_DOCUMENTS_DDL)
        return cls(vector_store, url)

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
        results = self._store.similarity_search_with_score_by_vector(
            vector, k=k, filter={"scope": {"$in": list(labels)}}
        )
        return [_to_chunk(document) for document, _distance in results]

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


# Columns from langchain_postgres' init_vectorstore_table: chunk_id (primary key), content,
# embedding, the metadata columns scope and document_id, and langchain_metadata (JSON) for the
# remaining fields (source, start, end). TABLE_NAME is a module constant, never user input.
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


def _row(chunk: Chunk, vector: list[float]) -> tuple[str, str, str, str, str, str]:
    literal = "[" + ",".join(repr(float(x)) for x in vector) + "]"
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


def _to_chunk(document: Any) -> Chunk:
    meta = document.metadata
    return Chunk(
        chunk_id=str(document.id),
        document_id=str(meta["document_id"]),
        text=document.page_content,
        source=str(meta["source"]),
        scope=str(meta["scope"]),
        start=int(meta["start"]),
        end=int(meta["end"]),
        section=str(meta.get("section", "")),
    )


def _row_to_chunk(row: tuple) -> Chunk:
    """A row of the keyword queries: chunk_id, content, scope, document_id, langchain_metadata."""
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
