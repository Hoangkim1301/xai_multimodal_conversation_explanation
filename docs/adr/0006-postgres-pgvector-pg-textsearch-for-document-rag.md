# 0006. Postgres + pgvector + pg_textsearch for document RAG

Status: proposed (2026-12-05)

## Context

The document RAG plugin (`docs/plans/document-rag.md`) needs dense and keyword search over
uploaded papers, filtered by scope (global or per model). The product aim is production grade
and the research aim is an ablation of retrieval components, so the keyword side should be true
BM25. Postgres is already planned for LangGraph persistence (issue #81), and an embedded store
(LanceDB, SQLite) was rejected as the production route.

## Decision

- Store chunks in Postgres with pgvector (HNSW index) through `langchain-postgres`
  (`PGVectorStore`).
- Use `pg_textsearch` (Tiger Data, PostgreSQL License, v1.0 GA April 2026) for BM25. Postgres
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
- Retrieval code sits behind our own `Retriever` protocol (ADR 0007), so the store can change.
