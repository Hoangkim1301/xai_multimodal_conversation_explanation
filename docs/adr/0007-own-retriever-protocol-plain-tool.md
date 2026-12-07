# 0007. Own `Retriever` protocol and a plain `@tool`, not LangChain retrievers

Status: accepted (2026-12-05)

## Context

LangChain v1 moved retriever classes to `langchain-classic` and its retrieval guide wraps
retrieval in a plain `@tool`. The LangChain retrievers index lists vendor retrievers only: no
BM25, ensemble/RRF, parent-document or Postgres retriever, and its rerankers call hosted APIs
with keys. `PGVectorStore` provides dense `similarity_search(query, k, filter)`; hybrid
configuration and `as_retriever` could not be verified from the documentation.

## Decision

- Reuse LangChain for splitting (`langchain-text-splitters`) and embeddings (`OpenAIEmbeddings`).
  Storage is not LangChain: it is plain `psycopg` SQL since #258 (ADR 0006 amendment), so
  `PGVectorStore` is not used.
- Define `retrieve(query, RagConfig) -> list[Chunk]` as our own small protocol in `rag/core`.
  Dense, keyword, BM25 and hybrid retrievers, with optional reranking, all implement it.
- The agent tool is a plain `@tool` function wrapping the protocol, like the existing tools.
- The reranker protocol is `rerank(query, docs) -> docs`, shaped like LangChain's
  `compress_documents(documents, query)`, so a LangChain reranker can be wrapped by a user plugin.
- No dependency on `langchain-classic`.

Spike confirmed (`langchain-postgres` 0.0.19): `HybridSearchConfig`'s keyword side is hard-wired to
`tsvector`/`ts_rank_cd` and it reuses a shared `fts_query`, so BM25 cannot plug in. BM25 scoring is
`pg_textsearch` inside Postgres; we write only the SQL query. RRF is our own short pure function.
`as_retriever` is inherited from `VectorStore` and unused.

## Consequences

- We write the keyword query, RRF and the endpoint and LLM rerankers ourselves (short).
- The tool and the Langfuse eval use the same interface for every retriever arm.
- If the spike shows `as_retriever` or `HybridSearchConfig` fit, they can be used inside a plugin
  without changing the protocol.
