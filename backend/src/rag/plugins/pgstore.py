"""Postgres chunk store on ``langchain_postgres`` v2 (``PGVectorStore``): dense search only.

Every search applies a scope filter on the ``scope`` column; the retriever always passes
the labels of the call, so another model's documents cannot match. Heavy imports stay
inside the functions, so importing this module is cheap.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_postgres.v2.indexes import QueryOptions

from src.rag.core.types import Chunk, DocumentSummary

TABLE_NAME = "rag_chunks"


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
        """Create the table and HNSW index on first use; refuse an index of another profile."""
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
        return cls(vector_store, url)

    def replace_document(self, document_id, chunks, vectors) -> None:
        """Delete the old chunks of ``document_id`` and insert the new ones in one transaction.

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
            cursor = conn.execute(_DELETE_DOCUMENT_SQL, (document_id,))
            return cursor.rowcount > 0

    def dense_search(self, vector, labels, k) -> list[Chunk]:
        if not labels:
            raise ValueError("A search needs at least one scope label.")
        results = self._store.similarity_search_with_score_by_vector(
            vector, k=k, filter={"scope": {"$in": list(labels)}}
        )
        return [_to_chunk(document) for document, _distance in results]


# Columns from langchain_postgres' init_vectorstore_table: chunk_id (primary key), content,
# embedding, the metadata columns scope and document_id, and langchain_metadata (JSON) for the
# remaining fields (source, start, end). TABLE_NAME is a module constant, never user input.
_DELETE_DOCUMENT_SQL = f"DELETE FROM {TABLE_NAME} WHERE document_id = %s"  # noqa: S608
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
    extra = {"source": chunk.source, "start": chunk.start, "end": chunk.end}
    return (chunk.chunk_id, chunk.text, literal, chunk.scope, chunk.document_id, json.dumps(extra))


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
    )
