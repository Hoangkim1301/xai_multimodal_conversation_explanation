# Document RAG plugin: plan

Status: plan, nothing implemented. Branch: `feat/document-rag`.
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
| Embeddings | `OllamaEmbeddings` or `OpenAIEmbeddings` (existing deps); model and optional base URL, default the LLM endpoint; model and dimension pinned per profile |
| Store | Postgres + pgvector + pg_textsearch in one custom image (built from a Postgres base), compose profile `rag`. `PGVectorStore` for ingestion, dense search, metadata filters and the HNSW index |
| Keyword search | `pg_textsearch` (true BM25, PostgreSQL License, Tiger Data, v1.0 GA April 2026) is the default; it needs `shared_preload_libraries` and a restart. Built-in `tsvector` (`ts_rank`, not BM25) stays only as an ablation arm that shows what BM25 adds |
| Fusion | RRF in our own short function (or `HybridSearchConfig` if the spike shows it supports RRF) |
| Retrieval interface | Our own small `Retriever` protocol in `rag/core`: `retrieve(query, RagConfig) -> list[Chunk]`. See 3.1 |
| Reranker | Optional; `none`, `endpoint` (rerank route), `llm` (chat scoring); model and optional base URL. Protocol is `rerank(query, docs) -> docs`, shaped like LangChain's `compress_documents(documents, query)`, so a LangChain reranker (Cohere, Pinecone) can be wrapped by a user-added plugin |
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
- Spike checks: read `langchain_postgres/v2` source (hybrid config, `as_retriever`) at the pinned
  commit.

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

## 8. Open items

- Whether `HybridSearchConfig` exists and supports RRF (otherwise our own fusion; BM25 side is
  our own query either way).
- Whether the custom Postgres image builds reliably (pg_textsearch is young: v1.0 in April 2026).
- Reranker route on the endpoint; otherwise the `llm` reranker.
- Whether the Qwen endpoint accepts page images in the format `create_llm()` sends.
- Real corpus chosen before phase 3; any PDF works for the spike.
