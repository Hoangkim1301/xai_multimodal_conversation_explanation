# Document RAG spike results (Phase 0, issue #245)

Date: 2026-12-05. The throwaway scripts in `spikes/document-rag/` named below have since been removed (see Git history). Downloaded PDFs and outputs sit in the
git-ignored `spikes/document-rag/.data/`. Machine: Windows 11, Docker Desktop 29.9.2, Python 3.13.12.

| # | Check | Result |
|---|---|---|
| 1 | Postgres image with pgvector and pg_textsearch | PASS |
| 2 | `langchain-postgres` v2 hybrid, `as_retriever`, filters | PASS (read), hybrid FAIL for our use |
| 3 | Embedding and rerank routes on the endpoint | PASS |
| 4 | Qwen VLM accepts page images as `create_llm()` sends them | PASS |
| 5 | `pdfplumber` render and VLM markdown quality | PASS, with a latency warning |

## 1. Postgres image: PASS

`spikes/document-rag/Dockerfile.postgres` (multi-stage: builds `pg_textsearch` from source on
`postgres:18-bookworm`, installs `postgresql-18-pgvector` from the PGDG apt repo, and sets
`CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]`). Compose snippet:
`compose.rag-spike.yaml` (profile `rag`). SQL: `check_postgres.sql`.

```
docker build -f Dockerfile.postgres -t rag-postgres-spike .     # succeeded, image 667 MB
docker run -d --name ragpg -e POSTGRES_PASSWORD=spike rag-postgres-spike
docker exec -i ragpg psql -U postgres < check_postgres.sql
```

Evidence: `SHOW shared_preload_libraries` = `pg_textsearch`; `PostgreSQL 18.7`; `pg_extension` lists
`vector 0.8.7` and `pg_textsearch 1.6.1`. `CREATE INDEX ... USING bm25(content) WITH
(text_config='english')` built (k1=1.20, b=0.75). `ORDER BY content <@> 'shapley feature importance'`
returned the two matching rows with negative BM25 scores, and `EXPLAIN` showed `Index Scan using
chunks_bm25`. `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` built and `EXPLAIN` showed
`Index Scan using chunks_hnsw`.

Notes:
- The latest `pg_textsearch` release is **v1.6.1** (2026-12-05); the plan says v1.0. The Dockerfile
  pins it with `ARG PG_TEXTSEARCH_REF`. Pin a tag that has been out for a while (v1.6.0 or older),
  not the day-old one, in the product image. The README states support for PostgreSQL 17, 18, 19.
- The build compiles C code on every image build (the build took over 3 minutes cold). Not run: restart
  persistence, a volume upgrade, or a build in CI.
- **pgvector HNSW dimension limit (surprise).** `vector` HNSW fails above 2000 dimensions
  (`column cannot have more than 2000 dimensions for hnsw index`), and `halfvec` above 4000. The
  endpoint's `qwen3-embedding-8b` has 4096 dimensions, so it cannot have an HNSW index in any form.
  `bge-m3` and `qwen3-embedding-0.6b` (1024) work (`CREATE INDEX` succeeded for `vector(1024)`).

## 2. `langchain-postgres` v2: source read

Latest on PyPI today: **0.0.19** (wheel downloaded and read, `langchain_postgres/v2/`).

- `HybridSearchConfig` **exists**: `v2/hybrid_search_config.py:193`. It takes `tsv_column`,
  `tsv_lang`, `fts_query`, `fusion_function`, `fusion_function_parameters`, `primary_top_k`,
  `secondary_top_k`, `index_name`, `index_type`. It is passed to `PGVectorStore` through
  `hybrid_search_config=` (`v2/vectorstores.py`, `v2/async_vectorstore.py:92,145`).
- **RRF is supported**: `reciprocal_rank_fusion(primary, secondary, rrf_k=60, fetch_top_k=4)` at
  `hybrid_search_config.py:119`. The default is `weighted_sum_ranking` (line 207). Its rank is 0-based
  (`1/(rank + rrf_k)`, line 164), a small departure from the textbook `1/(k + rank)` with rank from 1.
- **The keyword side is fixed to `tsvector`**: `async_vectorstore.py:726-733` builds
  `plainto_tsquery(...)` and `ts_rank_cd(...)`. Only the fusion function is pluggable, so BM25 from
  `pg_textsearch` cannot be used inside it. This confirms the plan's "BM25 side is our own query".
- **Stale-query hazard**: `asimilarity_search` (`async_vectorstore.py:799-806`) writes the first
  query into the shared `hybrid_search_config.fts_query` when it is empty, and line 714 then prefers
  the stored value over the later per-call `fts_query`. A store-level config therefore reuses the
  first query's keywords for the keyword side of every later query unless a fresh config is passed
  per call. Also, `fusion_function_parameters["fetch_top_k"]` is mutated at line 719. Source-read
  only, not executed.
- **`as_retriever`**: `PGVectorStore(VectorStore)` (`v2/vectorstores.py:21`) does not define it;
  it is inherited from `langchain_core.vectorstores.VectorStore.as_retriever` (confirmed present,
  `langchain-core 1.4.7` installed). `search_kwargs` (for example `{"filter": ...}`) are forwarded to
  `similarity_search(query, k, filter, **kwargs)` (`vectorstores.py:633`). It returns a
  `VectorStoreRetriever`, so no `langchain-classic` is needed. Not executed against a live store.
- **Filter operators** (`async_vectorstore.py:28-55`): `$eq $ne $lt $lte $gt $gte`, `$in $nin
  $between $exists`, `$like $ilike`, and `$and $or $not`. Metadata columns must be declared as
  columns for typed filters (line 1303 area).
- Indexes: `HNSWIndex`, `IVFFlatIndex`, `ExactNearestNeighbor` in `v2/indexes.py`. No BM25 index.

Decision: keep ADR 0007 as written. Dense search, filters and HNSW through `PGVectorStore`; our own
BM25 query and our own RRF. `HybridSearchConfig` is not used (wrong keyword engine, shared mutable
state). `as_retriever` exists but the `Retriever` protocol still wraps it if wanted.

## 3. Endpoint routes: PASS

`spikes/document-rag/probe_endpoint.py` (reads `LLM_BASE_URL`/`LLM_API_KEY` from `.env`; prints
neither). The endpoint is OpenAI-compatible and `GET /models` returned 30 models, including:

| Route | Model | Result |
|---|---|---|
| `POST {base}/embeddings` | `bge-m3` | 200, 1024 dims |
| `POST {base}/embeddings` | `qwen3-embedding-0.6b` | 200, 1024 dims |
| `POST {base}/embeddings` | `qwen3-embedding-8b` | 200, 4096 dims (too large for HNSW, see 1) |
| `POST {base}/rerank` | `qwen3-reranker-0.6b` | 200; `results[]` with `index`, `relevance_score`, `document` |
| `POST {base}/v1/rerank` | same | 404 `unsupported path: /v1/v1/rerank` (base already ends in `/v1`) |

The rerank body is Cohere/Jina style: `{"model", "query", "documents": [...]}`. A two-document test
scored the relevant text 0.499 and the irrelevant text 0.208. The rerank route is at
`{LLM_BASE_URL}/rerank`. The `llm` reranker fallback is not needed here.

Recommended defaults: embedder `qwen3-embedding-0.6b` or `bge-m3` (1024 dims, indexable);
reranker `qwen3-reranker-0.6b`.

## 4. Qwen VLM with page images: PASS

`spikes/document-rag/vlm_parse.py` calls `create_llm(reasoning=False, max_tokens=4096)` (a
`ReasoningChatOpenAI`, model `qwen-3.8-27b` from `AGENT_MODEL`) with a `HumanMessage` whose content is
`[{"type": "text"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}]`, the
same block shape as `backend/src/agent/thread_context.py`. The endpoint accepted it and read the page
(`input_tokens` 1198 for a 935x1210 PNG at 110 dpi). Five pages across two PDFs all returned text.

## 5. Render and VLM-to-markdown quality: PASS, slow

PDFs (public arXiv, not committed): SHAP `1705.07874` (10 pages), DiCE `1905.07697` (13 pages).

| Page | Render (pdfplumber, 110 dpi) | VLM time | Headings | Tables |
|---|---|---|---|---|
| SHAP p1 | 0.56 s (first call) | 72.9 s | 3 | 0 |
| SHAP p2 | 0.06 s | 83.8 s | 2 | 0 |
| SHAP p3 | 0.06 s | 44.7 s | 3 | 0 |
| SHAP p9 | 0.18 s | 80.5 s | 1 | 0 |
| DiCE p8 | 0.25 s | 72.9 s | 2 | 0 |
| DiCE p9 | 0.08 s | 86.1 s | 1 | 3 markdown tables |

- Headings: emitted as `#`/`##`/`###` with the section number kept (`## 2.2 DeepLIFT`,
  `### 5.1.2 Explaining linear ML models`). The title is `#`, subsections vary between `##` and `###`,
  so the plan's rule (depth from the section number, not from the `#` count) is right.
- Tables: DiCE p9 produced valid markdown tables with header row, cell values and `–` for empty
  cells. `pdfplumber.find_tables()` returned 22 candidates on that page (mostly figure noise), so the
  VLM is better than the fallback here. Cell-by-cell accuracy was not checked against ground truth.
- Equations came out as LaTeX (`$$ ... \tag{3} $$`). Page 1 kept authors, affiliations and the
  abstract in order.
- **Latency**: 45-86 s per page, about 1,000-2,000 output tokens, sequential. A 13-page paper is
  roughly 15 minutes sequentially. Concurrency was not measured; the plan's parallel-with-limit
  design is needed and its speedup depends on the endpoint. Reasoning tokens were 130-1150 per page
  even with `reasoning=False` (`reasoning_effort="low"`).
- `pdfplumber` render is cheap (0.06-0.56 s per page).

## Surprises

1. pgvector HNSW cannot index 4096-dim vectors (limit 2000 for `vector`, 4000 for `halfvec`).
2. `HybridSearchConfig` exists and has RRF, but its keyword side is `tsvector` only, and it stores
   the first query in shared config (stale keywords).
3. `pg_textsearch` is at v1.6.1, not v1.0; it moved 6 minor versions in 8 months.
4. VLM parsing is about 1 minute per page.
5. The VLM is told "no commentary" and complied; no fences or preambles appeared in the five pages.

## Recommended decisions

- Keep Postgres + pgvector + `pg_textsearch` (ADR 0006). No fallback to `tsvector` is needed; keep
  `tsvector` as the ablation arm only. Pin the extension tag and build in CI before relying on it.
- Keep own RRF and own BM25 query (ADR 0007). Do not use `HybridSearchConfig`. `PGVectorStore` for
  dense search, filters and HNSW is fine.
- Pin embeddings to a model of at most 2000 dimensions (`bge-m3` or `qwen3-embedding-0.6b`, 1024);
  record the dimension in the index profile. Do not offer `qwen3-embedding-8b` unless truncated.
- Rerank through the endpoint (`{base}/rerank`, `qwen3-reranker-0.6b`); the `llm` reranker stays an
  option, not a fallback.
- Ingestion must be a background job with progress and a time estimate (about 1 min per page
  sequentially); measure parallel throughput in Phase 1 before promising an estimate. Consider a
  smaller parser model or lower `max_tokens` if the endpoint rate-limits concurrency.
- Phase 0 stops here for review; no Phase 1 work started.
