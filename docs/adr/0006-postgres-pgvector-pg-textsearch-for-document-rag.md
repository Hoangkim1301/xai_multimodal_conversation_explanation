# 0006. Postgres + pgvector + pg_textsearch for document RAG

Status: accepted (2026-12-05)

## Context

The document RAG plugin (`docs/plans/document-rag.md`) needs dense and keyword search over
uploaded papers, filtered by scope (global or per model). The product aim is production grade
and the research aim is an ablation of retrieval components, so the keyword side should be true
BM25. Postgres is already planned for LangGraph persistence (issue #81), and an embedded store
(LanceDB, SQLite) was rejected as the production route.

## Decision

- Store chunks in Postgres with pgvector (HNSW index). All store access is plain `psycopg` SQL
  (`plugins/pgstore.py`). The first version used `langchain-postgres` `PGVectorStore`; see the
  amendment below.
- Use `pg_textsearch` (Tiger Data, PostgreSQL License; the spike built v1.6.1, pin a tag in the image, v1.6.0 or older) for BM25. Postgres
  built-in `tsvector` is kept only as an ablation arm.
- Fuse dense and BM25 rankings with RRF, in our own function unless `HybridSearchConfig` is
  verified to support RRF.
- Run it as a separate compose service under `COMPOSE_PROFILES=rag`, built from a small custom
  image. No Postgres means no document search; the tool is not registered.
- Rejected: ParadeDB (AGPL-3.0, or commercial), Chroma (its hybrid Search API was documented as
  Cloud-only), LanceDB (not the production route), pgvectorscale (needed only at millions of
  vectors).

## Consequences

- One more service and a custom image to build and maintain.
- `pg_textsearch` is young; the spike must show the image builds and runs reliably. The fallback
  is built-in `tsvector`, which weakens the BM25 claim.
- Managed Postgres without the extension will not work.
- pgvector HNSW rejects more than 2000 dimensions, so the embedder is pinned to 2000 or fewer (`bge-m3`, `qwen3-embedding-0.6b`: 1024); the dimension is part of the index profile.
- Retrieval code sits behind our own `Retriever` protocol (ADR 0007), so the store can change.

## Amendment (2026-12-05, #258): psycopg instead of `langchain-postgres`

`langchain-postgres` v2 runs its asyncpg engine on a background event-loop thread. Under
`langgraph dev`, blockbuster (LangGraph's blocking-call detector, on unless `--allow-blocking`)
rejected the `os.getcwd` call inside asyncpg's connect, so `search_documents` failed. The
production server (`langgraph_api` inmem runtime) enables the same detector. The fix drops the
library from the store: the table, the HNSW index, the dense query and the writes use `psycopg`.
The schema is unchanged (`chunk_id`, `content`, `embedding vector(N)`, `scope`, `document_id`,
`langchain_metadata JSON`, index `rag_chunks_langchainvectorindex`, the profile in the table
comment), so existing databases open as they are. ADR 0007's note on `PGVectorStore` no longer
applies to the store; `HybridSearchConfig` is still not used.

## Amendment (2026-12-16): SQLAlchemy Core with a connection pool

The store now runs on a synchronous SQLAlchemy Core engine (`create_engine`, `text()`,
`connection.execute`, `sqlalchemy.inspect` for the table, index and profile checks) with the
`postgresql+psycopg://` driver. Connections come from a pool per store (`RAG_DB_POOL_SIZE`,
default 5, and `RAG_DB_MAX_OVERFLOW`, default 5; `pool_pre_ping`, `pool_recycle` 30 min, and a
5 s pool wait), so a search reuses a connection instead of opening one. The ORM is not used.
The async rule stands: the blockbuster failure was asyncpg on a background loop, and a sync engine
does not start one. Schema, SQL and index names are unchanged, so existing databases open as they
are. `COMMENT ON` takes no bind parameters, so the profile string is quoted in code.

## Amendment (2026-12-16): uploads are global

The product no longer has a per-model scope. Every upload is stored with scope `global`, the upload form has no scope choice, and the agent's `search_documents` searches only global documents (it takes no model). The `scope` column and the `Scope` class stay, because the retrieval evaluation stores each parser and chunker configuration under its own `eval-*` scope in the same table. The agent never searches those scopes, and `GET /rag/documents` does not list them.
