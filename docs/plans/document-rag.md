# Document RAG plugin: plan

Status: implemented except the frontend panel (#252) and the corpus and ablation runs (#255). Branch:
`feat/document-rag`. Section 9 is the module layout as built, section 10 the ticket status. The
gotchas for the next agent are in `backend/AGENTS.md` ("Document RAG"); this file keeps the design
decisions and what changed from the plan.
Goal: let users upload papers and documents and let the agent search them, as an optional plugin
that costs the agent core nothing when it is off, and that doubles as a retrieval ablation study
for the research paper. Production standard, no over-engineering, reuse LangChain where it is
verified to exist.

## 1. Isolation rules (the plugin must not slow the core)

1. **Off by default.** `RAG_ENABLED=false`. When off: no `src.rag` import, no tool registered,
   no prompt text, no DB connection, no startup probe, no extra compose service.
2. **Lazy everywhere.** The `search_documents` tool imports `src.rag` inside the function body.
   The registry hook that registers it runs only when `RAG_ENABLED=true`. Heavy dependencies
   live in an optional extra (`pip install .[rag]`).
3. **Prompt cost only when useful.** The tool schema and prompt snippet are present only when
   RAG is enabled and at least one document is indexed (cached count, not a per-turn query).
4. **Ingestion never runs in the LangGraph process.** Upload returns a job id. Parsing (VLM)
   and embedding run in the FastAPI process as a background job with progress, cancel and a
   status endpoint. Chat never waits for ingestion.
5. **Query path is bounded and fail-soft.** It runs only when the model calls the tool, with a
   time budget, a cap on returned tokens and a lazily created connection pool. It returns an
   error string instead of raising (existing tool convention). The capability probe is cached
   with a TTL, never run per turn.
6. **Does not grow the context.** Returned passages have a token budget; old search results are
   summarised in history (shared with the context-growth work).
7. **Separate compose profile.** Postgres runs under `COMPOSE_PROFILES=rag`, like the Slack
   gateway.
8. **Guard tests.** With RAG off: the graph imports no `src.rag`, the tool list is unchanged,
   and graph build time and a one-turn latency check show no regression.

Layering: `src/rag/core/` is pure Python (protocols, `RagConfig`, registry, chunking glue,
fusion). `src/rag/plugins/` may import third-party libraries (`langchain-postgres`,
`langchain-text-splitters`, `psycopg`, HTTP clients). `agent/` touches `rag` only in the tool
wrapper and the conditional registry hook. `AGENTS.md` gets a note for the new layer.

## 2. Plugin contract (first user: RAG)

A plugin is a folder that may supply: tools, a skill (short description plus on-demand
instructions), config settings, API routes, frontend components, and a startup check that
reports whether it can run. The core knows only this contract; an off plugin loads nothing.
RAG is the first plugin. Later: `xai`, `coding`, `scheduler`. Profiles (XAI assistant,
always-on, coding, orchestrator) are a plugin list plus a generic prompt plus a runtime mode.
Moving the XAI tools and prompt into a plugin is gated by an eval-parity check (pass^k on the
existing `langfuse_eval` suite, prompt shipped under a new Langfuse label). Design the contract
minimally while building RAG; do not build the other profiles now.

## 3. Pipeline and stack

PDF -> vision model to markdown -> chunk -> embed -> store. The parsed markdown is stored with
the document (document record, not a cache), so documents can be re-chunked and re-embedded
without new VLM calls, inspected when an answer is wrong, and reused later by file-search tools.
No parse cache beyond that.

| Part | Choice |
|---|---|
| Parser | A vision-language model (Qwen 27B on the endpoint) with page images, through its own `RAG_PARSER_MODEL` and optional base URL (defaults to the agent model). Parsing is the only step that needs vision; once parsed, any text-only chat model can use RAG. `pdfplumber` is the fallback, `text` for md and txt. Pages parsed in parallel with a concurrency limit |
| Headings | The VLM is told to emit markdown headings; section path is carried across pages and depth is inferred from section numbers (`4.2` is depth 2). Fallback parser guesses headings from font size |
| Chunking | `langchain-text-splitters`: `MarkdownHeaderTextSplitter`, then `RecursiveCharacterTextSplitter` for oversize sections; tables and captions kept whole when they fit; section path prepended to each chunk (free, no LLM) |
| Embeddings | `OpenAIEmbeddings` against the OpenAI-compatible endpoint (`plugins/embedding.py`); model and optional base URL, default the LLM endpoint; model and dimension pinned per profile. **Capped at 2000 dimensions** (pgvector HNSW limit, see 3.2): `bge-m3` and `qwen3-embedding-0.6b` (1024, the default `RAG_EMBED_DIM`) work; `qwen3-embedding-8b` (4096) cannot be indexed |
| Store | Postgres 18 + pgvector + pg_textsearch in one custom image (`docker/rag-postgres`), compose profile `rag`. Plain `psycopg` SQL for the table, HNSW index, dense query, metadata filters and writes (`plugins/pgstore.py`). `langchain-postgres` is not used, see 3.2 |
| Keyword search | `pg_textsearch` (true BM25, PostgreSQL License, Tiger Data) is the default; it needs `shared_preload_libraries` and a restart. The image pins **v1.6.0** (`PG_TEXTSEARCH_REF`); the spike found v1.6.1 as the latest release, and the plan's "v1.0 GA" is out of date. Re-check the pin before any upgrade. Built-in `tsvector` (`ts_rank`, not BM25) stays only as an ablation arm that shows what BM25 adds |
| Fusion | RRF in our own short function (or `HybridSearchConfig` if the spike shows it supports RRF) |
| Retrieval interface | Our own small `Retriever` protocol in `rag/core`: `retrieve(query, RagConfig) -> list[Chunk]`. See 3.1 |
| Reranker | Optional; `none`, `endpoint` (`POST {base}/rerank`, Cohere-style body, default model `qwen3-reranker-0.6b`; `/v1/rerank` returns 404 because the base already ends in `/v1`), `llm` (chat scoring); model and optional base URL. Protocol is `rerank(query, docs) -> docs`, shaped like LangChain's `compress_documents(documents, query)`, so a LangChain reranker (Cohere, Pinecone) can be wrapped by a user-added plugin |
| Tool | A plain `@tool` function wrapping the retriever, like the other tools |
| Uploads | PDF, md, txt; file size limit as a deployment setting; no page limit. An estimate (pages, VLM calls) is shown before ingest and the user confirms |
| No Postgres | no document search; the tool is not registered |

### 3.1 Retriever: what was checked

- LangChain's `PGVectorStore` extends `VectorStore`. Its reference lists `similarity_search(query,
  k, filter, **kwargs)`, MMR and by-vector variants, with async twins. `as_retriever` is not
  listed on the class page and its per-method page returned 404; it is probably inherited from
  `VectorStore` but this is not verified for `PGVectorStore`.
- Hybrid: the reference page shows no hybrid method and no `hybrid_search_config` parameter;
  `HybridSearchConfig` could not be verified (a GitHub issue says its default fusion was linear).
- LangChain v1 moved retriever classes (for example `ContextualCompressionRetriever`) to
  `langchain-classic`, and its retrieval guide wraps retrieval in a plain `@tool`.
  `create_retriever_tool`, `EnsembleRetriever` and where `BaseRetriever` lives were not verified.
- Decision: do not build on `BaseRetriever` or classic retrievers. Use `PGVectorStore` for
  dense search, filters, indexes and ingestion; our own `Retriever` protocol and RRF for
  everything else; a plain `@tool` for the agent. No `langchain-classic` dependency.
- The LangChain retrievers integrations index (checked) lists vendor and partner retrievers only.
  It has no BM25, Ensemble/RRF, parent-document or Postgres retriever, and its rerankers
  (`CohereRerank`, `PineconeRerank`) call hosted APIs with API keys, so none replaces our
  Postgres retrieval or the bring-your-own-URL reranker.
- Spike checks (done, `document-rag-spike-results.md`): `langchain_postgres` 0.0.19 hybrid search
  is hard-wired to `tsvector`, so BM25 cannot plug in; `as_retriever` is inherited and unused.
  Retrieval stays on our own protocol (ADR 0007).

### 3.2 Store: psycopg, not langchain-postgres (#258)

- The first build used `langchain-postgres` `PGVectorStore`. Its v2 engine is asyncpg, and it runs
  that engine on a background event loop. Under `langgraph dev` and the production inmem server,
  LangGraph's blockbuster detector is on, and asyncpg's connect calls `os.getcwd` there, so
  `search_documents` failed with "Blocking call to os.getcwd" (#258).
- Decision: the store is plain `psycopg` (sync), in `plugins/pgstore.py`. No `langchain-postgres`,
  no `asyncpg`, no SQLAlchemy. The schema is unchanged, so existing databases open as they are.
  ADR 0006 carries the amendment.
- Consequence: the HNSW index and the dimension cap (2000) are ours to keep. `PgChunkStore.open`
  refuses a store whose index profile (embedding model and dimension, stored as the table comment)
  differs from the one requested.

## 4. Retrieval evaluation (main focus, in Langfuse)

- A Langfuse dataset (`simxai/rag-retrieval`) and an experiment run per config, as a new command
  in `langfuse_eval/` (read its `AGENTS.md` first). The task calls the retriever directly, with
  no agent in the loop. Recall@k, MRR and nDCG@k are code evaluators that write scores.
- Corpus: SIMXAI plus 8-12 papers (SHAP, LIME, Grad-CAM, DiCE, GEFA, V-CECE, general ML/DL).
  PDFs are git-ignored; the list, a fetch script and the question set are committed.
- Questions: about 100-150; factual, table lookup, multi-section, cross-document, unanswerable.
  LLM-generated candidates, manually verified subset, verified share reported.
- Gold: page and section spans, not chunk ids, so chunkers compare on the same ground truth.
- Metrics: Recall@k (1,3,5,10), MRR, nDCG@k by question type; scope-leak rate; ingest time and
  LLM calls; index size; query latency; parser fidelity (VLM text vs PDF text layer).
- Factors (four): parser (`vlm` | `pdfplumber`), chunker (`fixed` | `structure`), retriever
  (`dense` | `tsvector` | `bm25` | `hybrid`), reranker (`off` | `on`). Designs: one-factor
  ladder, leave-one-out, factorial over the main factors; bootstrap confidence intervals and
  paired tests; Markdown tables for the paper.
- Each retrieval emits one Langfuse span with the config and returned chunk ids.

## 5. Generation evaluation (extend, do not rebuild)

Existing: answer relevance, scope adherence, self-correction, RAGAS groundedness, correctness.
Add or adapt: faithfulness to retrieved passages (reuse RAGAS groundedness with the chunks as
context); citation precision and recall (deterministic); abstention accuracy on unanswerable
questions (deterministic); document-vs-model confusion (extend `scope_adherence`); tool-call
decision accuracy (deterministic); context precision and recall if the installed RAGAS provides
them (unchecked).

## 6. Switches

Read through `runtime_config.py` (file first, then env), like the LLM settings.

- Ingest-time (each distinct combination is an index profile): `RAG_PARSER`, `RAG_CHUNKER`
  (`fixed` | `structure`), `RAG_EMBEDDER` and model. Parent-child and LLM-written context lines
  are not implemented in the first version; they can return later as switches.
- Query-time (passed per call as a `RagConfig`): `RAG_RETRIEVER`, `RAG_RRF_K`, `RAG_RERANKER`,
  `RAG_QUERY_REWRITE`, `top_k`.
- Degradation: no embedder means keyword search only; no reranker means skip; no store means no
  tool. The tool result states the mode that ran.

## 7. Phases

0. Spike (throwaway script plus a short results note): build a Postgres image with pgvector and
   pg_textsearch; `langchain_postgres/v2` hybrid and `as_retriever` source check;
   embedding and rerank routes on the endpoint; the Qwen VLM with page images;
   `pdfplumber` page render; VLM markdown quality on a test PDF.
1. `rag/core`: protocols, `RagConfig`, registry, capability probe, chunking glue, RRF, tests.
2. Plugins: parsers, `PGVectorStore` adapter, keyword search, embedder and reranker adapters.
3. Retrieval eval harness in `langfuse_eval/`.
4. Integration: tool, upload and job routes, system prompt, frontend panel, compose profile, docs.
5. Run the ablations, write up, update `AGENTS.md` and `docs/agents/`.

Stop after phase 0 and review its results before phase 1. Record ADRs for: Postgres choice, the
`Retriever` protocol decision, the plugin contract.

Phase status: 0 done (`document-rag-spike-results.md`); 1 done (#246, #247); 2 done (#248, #249,
#250); 3 done (#254, the `rag-retrieval` command in `langfuse_eval/`); 4 done except the frontend
panel (#252 open; the routes, prompt, budget, tracing and compose profile are in); 5 open (#255:
corpus, question set and the ablation runs). ADRs 0006-0008 are accepted (ADR 0008 on 2026-12-05).

## 8. Resolved open items

- `HybridSearchConfig`: not used. Its keyword side is hard-wired to `tsvector`; RRF is ours
  (`core/fusion.py`).
- Postgres image: builds and runs (`docker/rag-postgres`, PG 18, pgvector from apt, pg_textsearch
  pinned to v1.6.0 and compiled from source, so a cold build takes minutes).
- Reranker route: `{base}/rerank` on the endpoint, `qwen3-reranker-0.6b`. The `llm` reranker is
  kept as the fallback, not needed by default.
- Page images: the endpoint accepts the VLM parser's page images from `create_llm()`; a live
  two-page parse ran (about 71 s with both pages in parallel).
- Embedder: the 2000-dimension cap (section 3). Remaining open: the real corpus, which is #255.

## 9. Module layout (as built)

```
backend/src/rag/
  __init__.py, __main__.py     CLI: ingest, rechunk (python -m src.rag)
  plugin.py                    PLUGIN: search_documents tool, skill, routes, startup check, hooks
  service.py                   runtime wiring (lazy store, embedder, chunker); the only stateful module
  availability.py              documents_indexed(): 30 s cached count, the per-call gate
  history.py                   stale search results summarised in the model's view
  api.py, uploads.py, jobs.py  /rag routes, upload validation, in-process ingest job pool
  telemetry.py                 one rag.search Langfuse span per search
  retrieval_eval.py           serve | ingest entry for langfuse_eval
  core/                        pure Python: types (Chunk, RagConfig, protocols), ids, format,
                               fusion (RRF), retrieval (plan_retrieval, build_retriever), rerank,
                               ingest (Parser protocol, ingest_bytes, rechunk), pages, structure
  plugins/                     third-party code: pgstore (psycopg), chunking (langchain-text-splitters),
                               embedding (OpenAIEmbeddings), parsers (VLM, pdfplumber), rerankers
backend/tests/rag/             one file per slice; Docker tests use marker rag_integration
docker/rag-postgres/Dockerfile Postgres image; deploy/compose.yaml service rag-postgres (profile rag)
langfuse_eval/                 rag-retrieval command (dataset, ingest, experiments, report)
```

## 10. Ticket status (2026-12-05)

| Ticket | Subject | State |
|---|---|---|
| #244 | Spec: document RAG plugin | open (umbrella) |
| #245 | Spike: Postgres image, LangChain hybrid, endpoint routes, VLM | closed |
| #246 | Plugin contract and off-by-default guard | closed |
| #247 | Search a markdown file end to end | closed |
| #248 | PDF ingestion with structure | closed |
| #249 | BM25 and hybrid retrieval with RRF | closed |
| #250 | Optional reranker | closed |
| #251 | Upload and ingestion job routes | closed |
| #252 | Frontend documents panel | open |
| #253 | Prompt snippet, context budget, tracing | closed |
| #254 | Retrieval eval harness in Langfuse | closed |
| #255 | Corpus, question set and ablation runs | open |
| #256 | Generation metrics for document answers | closed |
| #257 | Docs and ADR acceptance | this change |
| #258 | search_documents fails under langgraph dev (blocking call) | closed; psycopg store, section 3.2 |
