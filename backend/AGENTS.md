# backend/AGENTS.md — Backend-Specific Rules

> Backend coding agent context. Read root `AGENTS.md` first for global rules.

---

## CRITICAL: Documentation Fetching

**Before writing code that touches LangGraph, FastAPI, SHAP, LIME, or any XAI library**, fetch the current docs. Your training data WILL be outdated for these. See root AGENTS.md for URLs.

---

## Architecture Boundaries (Non-Negotiable)

```
xai/  → zero framework deps. Pure pandas/numpy/sklearn/torch.
conv/ → pure Python + pydantic. Imports xai/. No LangGraph/FastAPI.
agent/ → thin LangGraph wrapper. Imports conv/ + xai/. No api/.
api/   → FastAPI routes. Imports agent/ + models/. No frontend/.
```

If you need to cross a boundary, create an interface/dependency injection point — never import across layers directly.

## LangGraph Gotchas

- **Do NOT pass `checkpointer=` in `graph.py`** when using `langgraph dev`. LangGraph Server manages it automatically. Adding one causes double-persistence bugs.
- `graph.py` exports `with_tracing(builder.compile())` (`src/agent/tracing.py`). With no Langfuse keys it returns the compiled graph itself; with keys it returns `compiled.with_config({"callbacks": [...]})`, which must stay a `CompiledStateGraph` with its context schema. Server-run tracing further requires `langgraph-api` >= 0.10 (see root AGENTS.md, Langfuse section).
- **Guard layers (`src/guards/`, `GUARD_LAYERS`)** are optional `AgentMiddleware` plug-ins for the guard-layer ablation (`promptfoo/ablation/`). Empty by default: nothing under `src.guards` is imported. `_guard_middleware()` in `nodes.py` splits them by the `inner` attribute: outer layers wrap `TurnContext`, `inner = True` layers (L1) run after it, because `TurnContext.wrap_model_call` overwrites the system message. A `before_agent` gate (L3) ends the run with `{"messages": [...], "jump_to": "end"}` and needs `@hook_config(can_jump_to=["end"])`. Blocking work (torch import, model run) must not run on the event loop under `langgraph dev`: blockbuster rejects it and a rejected `import torch` cannot be retried in that process. Use `asyncio.to_thread`. Streaming clients see tokens before an `after_model` filter (L5) runs; the stored message is the cleaned one.
- `tools_condition` is imported from `langgraph.prebuilt` — it returns `"tools"` or `END`. We wrap it in `route_after_agent()` to route END directly to `END`.
- The graph is `START → prepare → agent → END`. `prepare_turn` (in `nodes.py`) writes the per-turn `model_catalog` and `active_image_id` into the state and emits the `analyzing` step. `agent` is a `create_agent` graph built once by `build_agent()` (`nodes.py`) and used directly as a node. The LLM loops model → tools → model until it replies without tool calls. Do not call the agent with `invoke` inside a node: its model tokens would not reach the stream.
- `XAIToolGuard` (`middleware.py`, `wrap_tool_call`) checks each tool call in code before it runs: model conflict or unknown `model_id`, missing image attachment for image tools, then `validate_args`. A refused call returns a `ToolMessage` with `"status": "not_executed"`, a `reason` and an `instruction`; the model then fixes the call or asks the user in its own reply. After `MAX_REJECTED_TOOL_CALLS` (3) refusals in one turn, the instruction tells the model to stop calling tools. An unknown `model_id` is refused even with a single model; the resolved ID always overrides the LLM-supplied one. An empty or non-object `instance` is refused. Tools in `UNGUARDED_TOOLS` (`bash`, `render_spec`, `load_skill`, `memory`) skip all of these checks. An exception raised inside a tool becomes a `{"error": ...}` tool message (no `not_executed` status); `GraphBubbleUp` still propagates.
- `with_thread_image` always attaches the chat image; there is no vision setting. A model that cannot read images fails the run and the chat shows the provider's error. `is_known_text_only_model` is used only by V-CECE. Encoded images are cached in a small bounded cache keyed by path, mtime and size.
- Known limit: a numpy-fitted model with no metadata and no `feature_names_in_` maps `instance` columns positionally, so a wrong extra key can give a silent wrong prediction.
- `TurnContext` (`middleware.py`) sets the model, system prompt and thread image per request (`wrap_model_call`, via `request.override`), caps a turn at `max_model_calls()` model calls with a fixed reply (`before_model`, `jump_to: end`): `MAX_MODEL_CALLS` (15), or `CODING_MAX_MODEL_CALLS` (100) when `CODING_ENABLED`. Per-turn data is read from the state and the typed run context (`runtime.context`), not closures, so the agent graph can stay static.
- System prompt source: `resolve_system_prompt` reads Langfuse `simxai-system-prompt` (label `production`, local `SYSTEM_PROMPT` as fallback). `XAIContext.prompt_label` picks another label for one run (prompt comparison, see `langfuse_eval/AGENTS.md`); an explicit label raises instead of falling back. The env var `SYSTEM_PROMPT_LABEL` (set by `scripts/start-system.ps1 -PromptLabel <label>`) sets the same label for the whole process; a per-run label wins. An eval `run` without `--prompt-label` against such a server uses that label but records `production` in its metadata, so pass the flag explicitly. Tests that patch `_fetch_langfuse_prompt` must accept an optional `label` argument only when they pass a label.
- Guard layers added after L1-L5: `L2T` (`l2_tiers.py`, auto/confirm/deny for `bash`; hosted mode refuses a confirm, local mode pauses with `interrupt()` for the user; `GUARD_TIER_MODE`), `L3T` (`l3_tool_output.py`, the L3 injection head on tool results through `wrap_tool_call`, replaces a flagged result with a notice). L5 also replaces remote images (markdown or `<img>`) with a notice, because a rendered remote image sends its URL, and so its query string, to that server. L2's regexes do not catch glob or staged-script evasions (`~/.e?v`, a script written first and run later); L2T does.
- `L3F` and `L3TF` are `L3` and `L3T` with an encoder fine-tuned end to end (`promptfoo/ablation/classifier/finetune.py`; encoder folder `GUARD_FT_MODEL_DIR`, default `models/guard-e5-small-ft`, git-ignored; heads and thresholds in `l3_weights_ft.npz`). It is a measured negative result: it did not beat the frozen encoder with logistic-regression heads (worse on unseen sources, 4-6/48 harmless requests refused vs 0/48; `promptfoo/ablation/results/L3-finetune.md`), so the shipped `L3` stays frozen. Training gotcha on Windows: with the Docker VM and other apps using the commit limit, `from_pretrained` (mmap) fails with os error 1455 and reading the whole weights file raises `MemoryError`; `finetune.py` reads the safetensors tensor by tensor and keeps the frozen word embeddings in fp16. Thresholds taken from a validation split of the training distribution do not transfer to a new source (5% false positives instead of 1%); take them from out-of-source predictions.
- Model choice is per tool call: the model passes `model_id`, the guard checks it against the catalog and injects the resolved ID. `model_used` is added to JSON tool results from the selected catalog entry; keep it to display-safe fields (name, modality, model type).
- `stream_writer()` (`middleware.py`, wraps `langgraph.config.get_stream_writer`) emits custom step events (`analyzing`, `tool_selected`, `running_tool`). The frontend ignores them; the trace comes from message parts.
- Multi-model routing is resolved by `XAIToolGuard` (`middleware.py`) through
  `resolve_model_for_state()` (`model_routing.py`), which takes and returns plain dicts
  (`routing_ok`, `selected_model_id`, ...); these keys are not `AgentState` fields.
  `graph.py` has no `route_model` node. The agent injects a compact `model_catalog` into the
  system prompt, and the model may emit `model_id` inside a tool call. Python validates that
  ID against the catalog and the guard injects the resolved ID into the tool call before it runs.
- The main `call_model()` node can return an `AIMessage` that contains both
  visible text and `tool_calls`. LangGraph will still continue into `tools`,
  so that intermediate text is streamed to the UI before the post-tool
  follow-up assistant message. If a turn should show only one final answer,
  suppress or strip visible text from tool-calling assistant messages.
- Tool functions must be **stateless** — `ToolNode` can execute them in parallel.
- **Title generation is NOT in the graph.** It's handled by a separate `POST /title` endpoint in `src/api/routes/title.py`. The frontend's `generateTitle` adapter calls this endpoint after the first run completes. This avoids `messages/*` event leaks from internal LLM calls inside graph nodes.
- Internal structured-output LLM calls, such as model routing, can still produce `messages` stream events when invoked inside a graph node. Tag the complete wrapped runnable with `nostream`; the frontend also filters `route_model` message metadata as a defense against provider/version-specific tag propagation issues.
- `get_llm_opinion()` makes an internal JSON-only LLM call inside `ToolNode`. It must invoke the model with the `nostream` tag so the transient JSON response never reaches the chat before the tool result and final assistant response.
- Chat attachments and MCP tool images are sent to the LLM as they are. Do not add a vision-capability flag or a text-only fallback: an image rejection reaches the chat like any other provider error, without a retry (`_retry_predicate`).

## Run Context (`XAIContext`)

- The client sends `context={"thread_id": ...}` on the run (LangGraph SDK `runs.stream(..., context=...)`); the frontend and the evaluation runner both do. `XAIContext` (`agent/context.py`, a dataclass) is the schema, passed to both `StateGraph(AgentState, context_schema=XAIContext)` and `create_agent(..., context_schema=XAIContext)`. Read it as `runtime.context` (a `Runtime[XAIContext]` parameter in nodes, `request.runtime` in middleware); it is `None` when the client sent no context, so `get_thread_id()` returns `None` then. There is no `configurable["xai_thread_id"]` fallback.
- The outer graph MUST declare `context_schema`: `langgraph-api` filters the request context by the graph's context JSON schema and silently drops keys it does not list. A dict context is coerced to the dataclass by the outer graph; the nested `create_agent` node inherits it from the parent runtime.
- The server rejects a run that sets both `config.configurable` and `context` (HTTP 400). Send `context` only.
- Add new per-run client data as a field on `XAIContext`; never put it in the graph state.
- `XAIContext.available_model_ids` limits the models the agent can see and use: `None` (key omitted) = every registered model, `[]` = none, a list = only those. `prepare_turn` writes the limited catalog into `model_catalog`; the guard resolves against that state catalog (not a fresh disk read), so a model outside the scope is `Unknown model ID`, the manual active model is a fallback only while inside the scope, and one model in scope is used without a `model_id`. With the scope empty (`models_restricted`) every model-sensitive call is refused ("All models are turned off"); never fall back to `loader.get_active()`. The web UI sends the user's choice; the evaluation runner sends only the scenario's models. Tests: `tests/agent/test_model_scope.py`.

## Tool Discovery Pattern

Tools are **subdirectories**, not flat files, and there are no manifests:

```
tools/
  prediction/
    tool.py        ← module-level @tool(parse_docstring=True) function(s)
  local_expl/
    tool.py
```

- To add a tool, create `tools/<name>/tool.py` with a `@tool(parse_docstring=True)` function. Discovery is automatic: `registry.py` (`discover_tools()`, result in `TOOLS`) imports `src.agent.tools.<name>.tool` for every folder that has a `tool.py` (names starting with `_` are skipped) and collects each module-level `BaseTool`. A tool module may define a module-level `ENABLED`; when it is false the module's tools are skipped (`genui` does this for `GENUI_ENABLED`). No `__init__.py`, manifest or registration is needed (`pkgutil.iter_modules` is not used because most tool folders have no `__init__.py`). `tools/__init__.py` has no re-exports; import a tool from its `<name>.tool` module.
- Duplicate tool names raise `ValueError` at startup, and an import error in any tool module propagates instead of being skipped.
- Disable a tool with the `disabled_tools` setting (`DISABLED_TOOLS` env var, comma-separated names). A name that matches no tool only logs a warning.
- The description the model sees is the docstring.
- `parse_docstring=True` pitfalls (verified against langchain-core 1.4): every line inside `Args:` that contains a colon starts a new argument, so continuation lines must not contain `:` (write prose, not `{"text": ...}` examples, after the first line of an argument). A docstring without an `Args:` section raises `ValueError`; an argument missing from `Args:` silently gets no description, and `tests/agent/tools/test_tool_schemas.py` fails when one is missing. The `Returns:` block is dropped from the description automatically. Document `model_id` with the exact catalog sentence, which the schema test checks.
- `get_local_explanation(prediction_label=...)` is currently informational: the body never reads it and always explains the model's own prediction. It stays in the schema because it is part of the documented function set (`FUNCTION_SPECS`); its description says so.
- When a tool's required arguments change, update `FUNCTION_SPECS` (`conv/function_spec.py`) too: `tests/agent/tools/test_tool_name_parity.py` fails if the spec's required arguments, the registry, `MODEL_SENSITIVE_TOOLS` or `IMAGE_INSTANCE_TOOL_NAMES` disagree.

## Plugin Contract

`src/agent/plugins.py` defines the minimal contract. A plugin is a package with a `plugin` module exposing `PLUGIN = Plugin(name=..., tools=[...], skill="...", settings=..., routes=<FastAPI router>, startup_check=<callable>, active=<callable>, history=<callable>)`; every field is optional. `active` and `history` run per model call (`TurnPlugins` in `agent/plugins.py`): `active` decides whether the plugin's tools and skill are offered, `history` rewrites the messages the model sees. `registry.py` keeps a `PLUGINS` map (name -> module path, enabled flag) and `load_plugins()` imports only enabled entries, runs their `startup_check`, and `TOOLS` appends their tools. An off plugin is never imported: no tool, prompt text, connection or import cost. Import and startup-check errors propagate, except `PluginUnavailable`: a startup check raises it when the plugin is enabled but cannot run, and `load_plugins` skips that plugin with a warning (its tools are not registered). `agent/` must not import `api/`, so `routes` is only carried; `api/app.py` `_mount_plugin_routes` mounts `routes` of each plugin in `agent_registry.LOADED_PLUGINS` (so an off or unavailable plugin has no routes). Settings flags are read through `src/config/runtime_config.py` (`rag_enabled()`, `RAG_ENABLED`, default false). `registry.collect_tools()` applies `DISABLED_TOOLS` and the duplicate-name check to plugin tools too. Three entries exist: `rag`, `coding` and `memory`. Tests: `tests/agent/plugins/`, `tests/agent/tools/test_registry_plugin_tools.py`.

### Document RAG (`src/rag/`, `RAG_ENABLED`)

- Layers: `src/rag/core/` is pure Python (types, ids, passage formatting, retrievers and `plan_retrieval`, RRF in `fusion.py`, ingest); `src/rag/plugins/` holds the third-party parts (`pgstore.py` on SQLAlchemy Core (sync pooled engine, psycopg 3 driver), `chunking.py` on `langchain-text-splitters`, `embedding.py` on `OpenAIEmbeddings`); `src/rag/service.py` wires them lazily and is the only place with runtime state; `src/rag/plugin.py` holds the `search_documents` tool (its body imports `src.rag.service`) and `PLUGIN`. Install with `pip install .[rag]`.
- The store is `rag_chunks` with `scope` and `document_id` metadata columns. Every upload is global (`scope` = `global`), and the product writes and searches only that scope. The `Scope` class and the store filter stay for the eval configurations (`eval-*` scopes, `retrieval_eval.py`), which the agent never searches. Every store search passes the labels of its `Scope`, so the filter cannot be left out. The embedding model and dimension are recorded as the table comment (the index profile); `PgChunkStore.open` refuses a mismatch.
- The table and HNSW index are created on first open, not at startup. The startup check (`service.probe`) only checks that the server answers and that pgvector is available (one short connect, no pool).
- `search_documents` takes only `query` and searches the global documents. It is not in `MODEL_SENSITIVE_TOOLS` (`model_routing.py`), so the guard never adds a model to it and never refuses it for lack of a model; the only refusal left is "All models are turned off" when the chat has no models. Its docstring is the description the model sees. It returns error strings (never raises) and runs under `RAG_TOOL_TIMEOUT_S`. Its passages are capped by `RAG_TOOL_MAX_TOKENS` (default 1500), an estimate of one token per four characters (`core/format.py`, `estimate_tokens`), not a tokenizer: whole passages in rank order, or one first passage cut with `...`.
- Per model call, the plugin contract adds two hooks (`agent/plugins.py`, `Plugin.active` and `Plugin.history`). `active` is `rag/availability.documents_indexed`: a document count cached for 30 s (`TTL_S`), read by `TurnContext` on each model call. With no documents, `search_documents` is left out of the bound tools and the skill text is not added, so the prompt and tool list match RAG off byte for byte. A failing or unreachable store counts as no documents. The cache is invalidated by `service.ingest_content` and `service.delete_document` in the FastAPI process only: the LangGraph server (which runs the agent) is a different process, so it sees a change after at most `TTL_S`.
- Gotcha: `plugin.skill` is injected only through `resolve_system_prompt(catalog, skills)`; a plugin with no `active` gate has its skill on every call.
- History (`rag/history.py`, `Plugin.history`): the tool returns `content_and_artifact`, the artifact being `{query, mode, passages}`. Earlier search results in the model's view are replaced by `[earlier document search for "q": passages [1] file ...]`; the latest stays whole. Stored messages are unchanged. Errors have no artifact and are not stubbed.
- Langfuse: each search is one `rag.search` retriever span (`rag/telemetry.py`), input the query, metadata the `RagConfig` and `max_tokens`, output the mode and the shown chunk ids. It nests under the turn trace because the tool copies the caller's context into its worker thread (`plugin.py`). No-op unless `tracing_requested()`.
- Upload routes live in `src/rag/api.py` (`/rag/...`, mounted via `PLUGIN.routes`). Validation is in `src/rag/uploads.py` (type by extension and content sniff, `RAG_MAX_UPLOAD_MB`, filename sanitising). Ingestion runs in `src/rag/jobs.py` on a thread pool (`RAG_INGEST_WORKERS`) inside the FastAPI process, by calling `service.ingest_content`. Job state is in memory only: a restart drops jobs, and stored documents stay.
- Cancel is checked at stage boundaries, per parsed PDF page, and between embedding batches (`IngestCancelled`, raised before the store is touched). `PgChunkStore.replace_document` is one SQLAlchemy `engine.begin()` transaction (DELETE chunks, DELETE and INSERT the `rag_documents` record, INSERT chunks), so a failed insert keeps the old copy. Writes use raw SQL on `rag_chunks`.
- Never use an async engine for the store (`langchain_postgres` `PGEngine`/`PGVectorStore`, asyncpg, SQLAlchemy async). Under `langgraph dev` and the production inmem server, blockbuster is on, and asyncpg's connect calls `os.getcwd` on its background loop: the search fails with "Blocking call to os.getcwd" (#258). `pgstore.py` is a sync SQLAlchemy Core engine on the psycopg 3 driver (`postgresql+psycopg://`, `create_engine`, `text()`, `connection.execute`, one pooled engine per store sized by `RAG_DB_POOL_SIZE` / `RAG_DB_MAX_OVERFLOW`); `tests/rag/test_rag_postgres_docker.py` runs open, write and every arm inside a running loop with `blockbuster_ctx()`.
- Retrieval: `RAG_RETRIEVER` (`dense` | `tsvector` | `bm25` | `hybrid`, default `hybrid`) is read per query into `RagConfig.retriever`; `RAG_RRF_K` (default 60) into `RagConfig.rrf_k`. `service.retrieve(query, config)` returns `(chunks, mode)`; the mode is shown in the tool result. Without an embedder (`RAG_EMBED_MODEL` empty) dense and hybrid run as BM25 and the mode reads `bm25 (no embedder)`. Ingest needs an embedder.
- Keyword arms are our own SQL in `pgstore.py`: `bm25` uses pg_textsearch's `<@>` (index `rag_chunks_bm25`); `tsvector` uses `ts_rank_cd` with an OR of the query words (index `rag_chunks_tsv`). Both indexes are created with `IF NOT EXISTS` on every `PgChunkStore.open`, after the table. `langchain_postgres`'s `HybridSearchConfig` is not used (ADR 0007: its keyword side is hard-wired to tsvector and it keeps the first query in shared config).
- Keyword hits carry the section path too: `section` is stored in the raw INSERT's `langchain_metadata` JSON and read by `_row_to_chunk`, which dense, bm25 and tsvector all use, so every arm shows it in its citations.
- RRF (`core/fusion.py`) uses 1-based ranks, `1 / (k + rank)`. Hybrid asks each arm for at least 20 candidates (`HYBRID_CANDIDATES`) before fusing. This differs from `langchain_postgres`'s 0-based rank.
- Model and server come from `runtime_config.embedding_config()`: `POST /setup/embedding` (section `embedding` of `simxai.json`), else `RAG_EMBED_MODEL` / `RAG_EMBED_BASE_URL`. A server entered in the Settings window never gets the LLM key. `service.runtime()` rebuilds when the model changes.
- Without a model the embedder is `None`: ingest stores chunks with a NULL vector and search runs keyword only. The index takes a new model only while it holds no vector. `PgChunkStore` never embeds (the callers pass the vectors).
- `rag_enabled()` can be switched in the Settings window. With `RAG_DATABASE_URL` set, `api/app.py` mounts the RAG routes even while it is off (they answer 404), because the switch restarts only the agent.
- Reranker, **keep it off** (#255 ablation: `qwen3-reranker-0.6b` via the endpoint lowered Recall@1 from 0.52 to 0.20 and Recall@10 from 0.92 to 0.81 on the real corpus, cause unconfirmed; the `llm` reranker is untested). The implementation stays for ablation. (`RAG_RERANKER` none | endpoint | llm, default none; read per query into `RagConfig.reranker`, so eval can toggle it per call). The protocol is `rerank(query, docs) -> docs` (`core/types.py`, ADR 0007). `core/rerank.py` holds the logic: with a reranker on, the pool is `max(top_k * 4, 20)`, reranked, cut to `top_k`. The transports are in `plugins/rerankers.py`. Endpoint: `POST {RAG_RERANKER_BASE_URL or LLM_BASE_URL}/rerank`, Cohere-style body `{model, query, documents}`, reads `results[].index` and `relevance_score` (the base already ends in `/v1`; `/v1/rerank` returns 404). The default model is `qwen3-reranker-0.6b`, about 0.8 s for three passages. LLM: one `create_llm` call tagged `nostream` (it runs inside ToolNode) that returns JSON scores for at most 30 passages. Any failure is a skip, not an error: a missing URL, an HTTP error, a timeout after `RAG_RERANKER_TIMEOUT_S` (5), an unusable reply, or a document that was not a candidate. The mode then reads `<mode>, rerank skipped: <reason>`, and the warning logs once per reason. Keep `RAG_RERANKER_TIMEOUT_S` well below `RAG_TOOL_TIMEOUT_S` (10), because the search tool gives up at its own timeout.
- Open work (#257 status): the frontend documents panel (#252) and the corpus, question set and ablation runs (#255). The rest is built. Plan and ticket status: `docs/plans/document-rag.md` (sections 9 and 10).
- Ingest from the host: `python -m src.rag ingest <file.md|.txt|.pdf>` stores a global document (needs `RAG_DATABASE_URL`). `GET /rag/documents` lists only global documents, and the agent's document count (`availability.documents_indexed`) counts only those too. Re-chunk a stored document with `python -m src.rag rechunk <doc id or file name>`: it reads the stored markdown and never calls the parser or the VLM.
- PDF ingest (#248): one `Parser` protocol lives in `core/ingest.py` (`name`, `page_count(content)`, `parse(source, content, *, progress, cancel)`). `TextParser` serves `.md`/`.txt`; `plugins/parsers.py` has `VlmParser` and `PdfplumberParser`, both reporting one `IngestProgress(stage="parsing", pages_done, pages_total)` per page and checking `cancel` per page. The `UnavailablePdfParser` stub is gone. `RAG_PARSER` picks `vlm` (default), `pdfplumber`, or `text`; `text` makes `service.pdf_parser()` raise `ParserUnavailable` (estimate 501, job fails). `service.estimate_content` takes its page count from the parser and counts VLM calls only for `vlm`. `RAG_CHUNKER` picks `structure` (default: `MarkdownHeaderTextSplitter`, then paragraph packing; tables and captions stay whole when they fit) or `fixed`. The parsed markdown is stored in `rag_documents` with the parser and chunker names; the chunk text starts with the section path (`4 Method > 4.2 DeepLIFT`) and citations print it. `core/structure.py` normalises heading levels from section numbers first, so the stored markdown is canonical: never re-normalise it on re-chunk. `RAG_CHUNKER=contextual` (`ContextualChunker`, Anthropic contextual retrieval) wraps the structure chunker and asks an LLM (`RAG_CONTEXT_MODEL`) for one note per chunk, stored in `Span.context` and embedded after the section path, so dense and BM25 both see it; offsets and citations are unchanged. A failed call leaves that chunk plain. `rechunk` re-applies it from stored markdown with no VLM call, so compare chunkers on one parse. `estimate_content` counts base chunks and makes no LLM call.
- Page markers (#254): parsers write `<!-- page N -->` before each page (`core/pages.py`, `markdown_from_pdf_pages(page_markers=True)`, the VLM join). The markers stay in the stored markdown because chunk offsets index it, and `_embedded_text` strips them from chunk text. `page_range(markdown, start, end)` derives a chunk's pages at query time, ignoring whitespace and marker lines at the span edges; no schema change. Markdown without markers has no pages. `python -m src.rag.retrieval_eval serve|ingest` is the entry for `langfuse_eval` (JSON lines; eval scopes are `eval-<parser>-<chunker>`).
- Gotchas: `MarkdownHeaderTextSplitter` drops blank lines and strips lines, so `plugins/chunking.py` maps its documents back to source offsets by line matching. `pdfplumber` and the PDF renderer are not thread-safe: pages are rendered on the caller's thread, only the model calls run in parallel (`RAG_PARSER_CONCURRENCY`). A VLM page takes roughly 35-70 s on the endpoint (one live 2-page run: 71 s with both pages in parallel). A corrupt PDF raises `ValueError("The file is not a readable PDF.")`, which the job reports as its error.
- Docker tests: `tests/rag/test_rag_postgres_docker.py` (marker `rag_integration`) build `docker/rag-postgres` and run it. They skip without Docker. Only the embedder is faked. `tests/rag/test_rag_structure_postgres.py` covers PDF ingest on the real store, including a PDF uploaded through the job route and found by a bm25 search with its section path.
- Dimensions (#257): the HNSW index rejects vectors above 2000 dimensions. Supported embedders: `bge-m3` and `qwen3-embedding-0.6b` (1024, the `RAG_EMBED_DIM` default). `qwen3-embedding-8b` (4096) cannot be indexed. The dimension and model are the index profile; `PgChunkStore.open` refuses a store built for another profile (`RagUnavailable`), so a model change needs a new store and a re-ingest.
- Cold start (#257): `_startup_check` runs `probe()`, then `service.warm_in_background()`, a daemon thread that builds the runtime (opens the store, about 7 s cold, longer than `RAG_TOOL_TIMEOUT_S`). It returns at once and never runs on the event loop. A search during the warm waits on the same `_runtime_lock` and is still bounded by its timeout. A failed warm is logged and nothing is cached, so the next use retries. The startup check runs once per process: a store that comes up after the agent started leaves the tool unregistered until the agent restarts.
- Freshness (#257): the agent sees an ingest or delete within about 30 s (`TTL_S`), not at once, because the LangGraph process caches the document count. FastAPI invalidates only its own cache.
- Timeouts (#257): `create_llm(timeout_s=...)` bounds each HTTP request of one client (the OpenAI `timeout`). Chat clients pass none, as before. The VLM parser passes `RAG_PARSER_TIMEOUT_S` (default 120 s) and the LLM reranker passes `RAG_RERANKER_TIMEOUT_S`. The OpenAI SDK still retries (`max_retries` 2), so one hung VLM page can take up to three timeouts. Tests: `tests/agent/test_llm_factory.py`, `tests/rag/test_rag_timeouts.py`.
- The embedder reads `llm_config()` on every call (`LlmEndpointEmbedder`): the runtime is built at startup, before a new user has entered the LLM connection in Settings.
- Deployment (#257): `Dockerfile.backend` installs `.[xai,mcp,rag]`, so the image carries the RAG libraries while `RAG_ENABLED` stays false. `docker build --check -f Dockerfile.backend .` lints it without a build. `deploy/compose.yaml` defines `x-rag-env` (the RAG settings, with defaults repeated from `settings.py`) and gives it to both `backend` and `agent`. Before #257 only `agent` had them, so FastAPI mounted no `/rag` routes and ingest could not run. Change a default in both places.
- Uploads: RAG upload bytes are held in FastAPI memory until confirmed; RAG never writes to `UPLOAD_DIR`. The model and instance stores do, so `UPLOAD_DIR` must still be one absolute path that FastAPI and LangGraph share (see "Backend Notes" below).

### Coding (`src/coding/`, `CODING_ENABLED`)

- One tool, `bash(command)`, like mini-swe-agent: reading, writing and editing files are shell commands. Off by default; with the flag off nothing imports `src.coding` (test: `tests/agent/plugins/test_coding_plugin_registry.py`). It runs commands on the host with the server's rights, so it is for trusted private use only; `scripts/start-system.ps1` refuses `CODING_ENABLED=true` while the Slack gateway is on.
- Files: `shell.py` finds bash (`CODING_SHELL`, else `/bin/bash`, else Git Bash on Windows; never `bash.exe` from the PATH, which is the WSL launcher), `execution.py` has `LocalBackend` (the replaceable `ExecBackend` seam for a container backend later), the shell environment, output truncation and the JSON result, `plugin.py` has the tool, the per-thread workspace and the startup check.
- Each call is `bash -c <command>` in a fresh process group with stdin closed. The shell gets an allowlisted environment (PATH, HOME, system variables) plus mini-swe-agent's pager and progress-bar settings, so `LLM_API_KEY`, Langfuse keys and database URLs are not visible to commands. A call stops after `CODING_COMMAND_TIMEOUT_S` (30) and its whole process tree is killed (`taskkill /T /F` on Windows, `killpg` elsewhere). Output over 10000 characters keeps its first and last 5000 with an `<elided_chars>` note. Result: `{"returncode", "output", "exception_info"}` (plus `warning` when cut). The tool never raises.
- Workspace: `CODING_WORKSPACE` (absolute) holds one folder per thread, named by the thread id from `ToolRuntime.context` (`XAIContext.thread_id`); an id that is not a plain name becomes a short hash, so it cannot leave the workspace. Calls of one thread run one at a time (a lock per folder), because `ToolNode` can run tools in parallel. Without a thread id the folder is `no-thread`.
- Startup check: a missing or relative workspace, or no bash raises `PluginUnavailable`, so the agent starts without `bash` (and the coding prompt still mentions it): read the startup log.
- The guard (`UNGUARDED_TOOLS`) lets `bash` through before any model routing, image or `FunctionSpec` check. The model-call cap is 100 when coding is on. `recursion_limit` needs no change: LangGraph 1.2.0's default is 10007 and `create_agent` binds 9999 (checked in the installed packages), far above 100 calls.
- The tool description is built at import: it names the system (Windows with Git Bash, or the platform), the timeout and the per-chat folder. The Langfuse prompt only substitutes `{{model_catalog}}`, so such facts belong in the description.
- Not built: read, write, edit and grep tools, a container backend (Terminal-Bench), a wall-clock limit, compressing old tool output in the history, and a local fallback of the coding prompt (coding mode needs Langfuse for `simxai-system-prompt-coding`).

### Memory (`src/memory/`, `MEMORY_ENABLED`)

- One tool, `memory(command, ...)`, Anthropic's memory-tool commands on `/memories` (ADR 0014). Off by default; off means `src.memory` is never imported. The commands are our own code on plain files (`memory/files.py`, no Anthropic package, no extra). `create` refuses an existing file; a URL-encoded `%2e%2e` is just a folder name inside the root.
- Settings: `MEMORY_DIR` (absolute, required, else `PluginUnavailable`), `MEMORY_SCOPE` (`global` shared by all chats, or `thread`), `MEMORY_MAX_FILE_CHARS` (20000, per write), `MEMORY_MAX_VIEW_CHARS` (16000). Files sit in `<dir>/global/memories/` or `<dir>/threads/<thread>/memories/`. Compose mounts `simxai_memories` at `/app/memories`.
- The skill text tells the agent to view `/memories` first and to write lessons to `/memories/lessons.md`. Global memory is shared by every user (no auth). Not built: total size cap, expiry, per-user scope, frontend card.

### Generative UI tool (`src/agent/tools/genui/`, `GENUI_ENABLED`) and skills (`src/agent/skills/`)

- `render_spec` is an ordinary discovered tool (ADR 0011). Its `tool.py` sets `ENABLED = genui_enabled()` and imports `jsonschema`/`jsonpatch` inside functions, so with the flag off the tool is skipped and neither library is imported (test: `tests/agent/tools/genui/test_genui_tool.py`). Both libraries are base dependencies. It is in `UNGUARDED_TOOLS` with `bash` and `load_skill` (a test keeps the set equal).
- `core/` is pure Python: `catalog.py` loads `catalog.json` (exported by `frontend/scripts/export-genui-catalog.mjs`, never edit by hand), `spec.py` applies JSONL patches (`jsonpatch`; a bad line becomes an `invalid-patch` issue, never an exception), `validate.py` mirrors `validateSpec` of `generative-frame` and `format_issues` its feedback text. Parity is pinned by the golden cases inside `catalog.json`.
- `render_spec` returns `content_and_artifact`: the text for the model, and `{title, version, spec, issues}` as the artifact for the browser. It finds its previous spec for a title in the thread's earlier `render_spec` artifacts (`runtime.state["messages"]`), so it stays stateless. It refuses (error string, no artifact) until a `load_skill` call for `generative-ui` is in those messages (the AIMessage tool call or the loaded ToolMessage). Its schema and description come from `catalog.json`; `test_the_tool_schema_matches_the_exported_input_schema` fails when they drift.
- Skills (`src/agent/skills/`, ADR 0011): `<name>/SKILL.md` folders in the Agent Skills format (frontmatter `name` = folder name, one-line `description`, optional `requires_tools`; body = instructions). `loader.py` scans the shipped root then `SKILLS_DIRS` (a later root wins), applies `SKILLS_ALLOW` and `SKILLS_MAX_CHARS`, and skips a bad folder with a warning. A folder with a `-` is not an importable package: `src/agent/skills/__init__.py` is, and `pyproject.toml` ships `*/SKILL.md` as package data.
- `load_skill(name)` is built by `build_load_skill_tool(skills)` in `loader.py` and appended by `registry.with_load_skill()` after the tools are known, so `requires_tools` can hide a skill (a flag or `DISABLED_TOOLS` removing its tool). It has no `tools/load_skill/` folder, so `discover_tools()` cannot register it twice. The description holds the index; the result is the body plus the folder path; an unknown name returns an error string. No skill available, or `load_skill` in `DISABLED_TOOLS`: no tool. The scan runs once at import; a new skill needs a restart. Tests: `tests/agent/skills/`.
- The `generative-ui` skill is generated (`frontend/scripts/export-genui-catalog.mjs`): never edit its `SKILL.md`. Not validated in Python: formulas, unfilled placeholders, `repeat`. Details and open items: `docs/agents/genui.md`.

### Widget tools (`src/agent/tools/widget/`, `GENUI_WIDGETS_ENABLED`)

- `build_widget(request, title, source_call_ids)` and `edit_widget(title, change)`: one `nostream` internal `create_llm()` call each, system prompt `rules.md`, returns `content_and_artifact` (short text, `{title, version, html, source_call_ids}`). Never raise. Both are in `UNGUARDED_TOOLS` (a test keeps the set equal). Tests mock `create_llm`: `tests/agent/tools/widget/`. Details: `docs/agents/genui.md`.
### MCP client (`src/mcp_client/`, `MCP_ENABLED`, docs/adr/0012)

- The Features tab can switch it too (`simxai.json` `mcp_enabled`, which beats the environment) and lists the server names and transports. `start-system.ps1` sees only the environment, so `mcp_enabled()` itself refuses a UI-enabled stdio server unless `SLACK_GATEWAY_ENABLED` is false. The tab can also add and remove servers reached by URL (`POST`/`DELETE /setup/mcp`, saved to `mcp.json`; the server must answer before it is saved; the token is never returned). Never let the API add a `command` server: the API has no authentication and that server runs a command, so those are added by editing the file.

- Tools of the MCP servers in `MCP_CONFIG` (default `~/.simxai/mcp.json`; absolute path, `{"mcpServers": {...}}` format; copy `mcp.example.json`). `langchain.mcp.MCPAdapter` (beta, needs `pip install -e "backend[mcp]"`) does the work; several servers get their name as tool-name prefix. No `${VAR}` expansion: FastMCP has none, so keep tokens in the git-ignored `mcp.json`.
- Startup check lists tools and disconnects (`MCP_CONNECT_TIMEOUT_S`); a failing server is skipped with a warning, `PluginUnavailable` when all fail. `connections.py` keeps one connection per server open between calls (opened by the first call, shared by all chats), so a browser server keeps its page. All connections live in one background loop, exempt from blockbuster. Never put several servers in one FastMCP `Client`: it restarts all of them on every call. Only an expired HTTP session is retried; any other failed call may have run already; the adapter turns server errors into tool errors. Server elicitation is declined (no UI form). MCP output is untrusted text; not truncated.
- Codemode: the model gets no MCP tool directly except the `MCP_APPROVE` ones. `codemode.py` offers one tool, `codemode(code)`, that runs JavaScript in QuickJS (`quickjs-rs`, in the `mcp` extra) with the other MCP tools as `tools.<name>`; its description lists servers and signatures. Images returned by those tools are attached to the result by the host (last `MAX_IMAGES`), so scripts never pass them on. Approval cannot be asked inside a script, so gated tools stay separate and scripts cannot call them. Each run gets a new thread, event loop and JS context (`asyncio.to_thread`; quickjs `ThreadWorker.run_async` waits for its thread on the caller's loop, which blockbuster rejects). A cancelled run makes no further calls. The thread exempts itself from blockbuster. Middleware (guards, retries, tool trace) sees only `codemode`, never the calls inside it; `codemode` is in `NON_RETRYABLE_TOOLS`. `Plugin.main_only` keeps MCP tools from subagents. `DISABLED_TOOLS` names are filtered in the plugin because scripted tools never reach the registry. Playwright returns a screenshot image only when no `filename` is passed.
- The plugin is `unguarded=True`: `XAIToolGuard(unguarded_tool_names(plugins))` lets its tools through, beside `UNGUARDED_TOOLS`.
- `MCP_APPROVE` (explicit agent-visible names, no `*`) fills `Plugin.approve`. `agent/approvals.py`: with `GUARD_TIER_MODE=local` a `HumanInTheLoopMiddleware` (approve/reject) pauses the call; otherwise (default `hosted`) `RefuseGatedTools` answers with a `not_executed` ToolMessage. The Slack gateway cannot answer interrupts.

## Hardening middleware (`HARDEN_*`, docs/adr/0013)

LangChain's built-in middleware, configured in `build_agent()` through `_hardening_middleware`
(`src/agent/nodes.py`). Retries and the tool-call limit are on by default; summarization is off. Off settings add nothing. Settings are read when the agent is built, so a
change needs a restart. Gotchas:

- Model side goes after `TurnContext`; tool side after `XAIToolGuard`. Keep `test_guards.py`'s
  "inner guard right after TurnContext" order intact.
- The model-call cap is still `TurnContext`'s `MAX_MODEL_CALLS`. Do not add `ModelCallLimitMiddleware`.
- Retry predicate `_retry_predicate` must keep skipping `GraphBubbleUp` and the image-rejection
  error, or a graph interrupt or the text-only retry gets delayed by backoff.
- `bash` and `task` are in `NON_RETRYABLE_TOOLS`; add any new side-effecting tool there.

## LLM Provider Pattern

`create_llm()` in `llm_factory.py` builds the chat model. Only the OpenAI-compatible provider is supported. `TurnContext` (per request), `title.py` and `get_llm_opinion` call it; `build_agent()` itself passes a placeholder model that raises if invoked:

**`openai-compatible`** (aliases `openai`, `openai_compatible`): `ReasoningChatOpenAI` (`src/agent/llm/openai_chat.py`), a `ChatOpenAI` subclass. `LLM_API_KEY` is optional for servers that need none. Any other `LLM_PROVIDER` value is rejected: the saved file is ignored with an error log and the env values are used.

Reasoning is stored as content blocks in streamed chunks and in full messages: `thinking` blocks from `ReasoningChatOpenAI` (`src/agent/llm/reasoning.py`). Read text from a response with `message_content_to_text()`, never `str(content)`. Streamed chunks always carry a list of blocks (thinking at `index` 0, text at `index` 1) so LangChain merges them; a stream must not mix plain string and block content.

`create_llm()` is called per request by `TurnContext` (not at module load or in `build_agent()`) so a missing endpoint doesn't block LangGraph Server startup.

**Read LLM settings through `llm_config()` (`src/config/runtime_config.py`), never `settings.llm_*` or `settings.agent_model`.** `llm_config()` returns the setup-window values (`llm` section of `SIMXAI_DATA_DIR/simxai.json`) when present and otherwise the env/`.env` values. It re-reads the file when its mtime or size changes, so the FastAPI and LangGraph processes both pick up a change without a restart. Tests patch `settings` fields for the fallback path and write a file under `tmp_path` (with `monkeypatch.setattr(settings, "simxai_data_dir", ...)`) for the saved path. `save_llm_config` and `save_app_settings` are the only writers of that file; the setup routes live in `src/api/routes/setup.py`, and its probe calls the endpoint's model-list route (`<base_url>/models`).

`create_llm()` passes `stream_usage=True` so the server's token counts reach `AIMessage.usage_metadata` (the composer's context ring reads them). `LLM_CONTEXT_WINDOW` (`256000` or `256k`, default 256k, blank means default) is the model's window in tokens; it is only reported by `GET /health` as `context_window`, never enforced by the backend. `TurnContext` also calls `with_context_split` after each model call: it stores a rough estimate (four characters per token) of the system prompt and the tool schemas in the reply's `additional_kwargs["context_split"]` for the ring's hover breakdown, and never raises.

**A setting the user can change in the Settings window** is saved to the `settings` section of `SIMXAI_DATA_DIR/simxai.json` (`save_app_settings`, route `POST /setup/preferences`) and read per request through an accessor in `runtime_config.py` (`thinking_enabled()`, `context_window()`), never `settings.<name>`. The file holds only changed values; the rest come from env. A value read only at agent build time does not take effect this way. The four feature switches (`genui`, `genui_widgets`, `memory`, `subagents`) are read through `_flag()` at startup, and `POST /setup/features` then runs `SIMXAI_AGENT_RESTART_CMD` (standalone image: `supervisorctl ... restart agent`; unset: the user restarts).

**Build the client key with `client_api_key(config)` from `src/config/runtime_config.py`, not `config.api_key`.** It returns a placeholder when no key is set, which is how vLLM started without `--api-key` is supported. Client construction lives only in `create_llm()` (`llm_factory.py`); `TurnContext` and `title.py` call it.

- The repository-root `.env` is shared with Docker Compose and therefore contains deployment
  variables such as image names and host ports. `Settings` must keep `extra="ignore"` so those
  unrelated dotenv entries do not prevent LangGraph from importing the graph from the repo root.

## XAI Method Gotchas

- **SHAP dispatch**: `TreeExplainer` for tree models (RF, XGBoost, LightGBM), `DeepExplainer` for neural nets, `KernelExplainer` as fallback. Never assume which explainer to use — check `model_type` from the model loader.
- **Matplotlib → PNG**: SHAP/LIME produce Matplotlib figures. Convert to base64 PNG before sending to frontend. Never send raw Matplotlib objects. Tabular explanations return plain JSON (`feature_importances`, `top_positive`/`top_negative`, `top_features`); Plotly is not a dependency and no `plot_json` is sent.
- **Sync in async**: SHAP/LIME are synchronous. FastAPI routes are async. Wrap XAI calls in `run_in_executor` or use `asyncio.to_thread()`.
- **`test_models.py` lives in `src/`** (not `tests/`) because `pickle.load()` needs the class importable from the app package. If TinyCNN were in `tests/`, unpickling fails with `AttributeError: Can't get attribute 'TinyCNN'`.
- **Text modality detection**: `loader._detect_modality()` treats a model as text if it has a `tokenizer` attribute, is a `transformers.Pipeline`, or is an sklearn `Pipeline` containing a standard text vectorizer.

## API Route Inventory

| Route | Method | Purpose |
|-------|--------|---------|
| `/health` | GET | Health check, model count |
| `/upload` | POST | Upload `.pkl` classifier |
| `/upload/training-data` | POST | Upload CSV training data |
| `/models` | GET | List uploaded models |
| `/models/{id}/activate` | POST | Set active model |
| `/models/{id}/rename` | POST | Rename model |
| `/models/{id}` | DELETE | Delete model |
| `/upload/instance` | POST | Upload image/text instance |

There are no `/explain/*` routes. The evaluation suite is a separate
black-box client under the repository-level `langfuse_eval/` package and does
not require FastAPI explanation routes or production instrumentation.

## Model Registry

- Models stored in `uploads/` with `registry.json` persistence
- `restore_registry()` called at FastAPI startup (lifespan) to reload previous sessions
- Each model entry: `id`, `filename`, `model_type`, `uploaded_at`, `metadata`
- `instance_store.py` handles image/text instances separately from model files
- FastAPI writes attachments while LangGraph reads them in another process. Keep
  `instance_store.py` file-signature refreshes on public reads so uploads and
  replacements become visible without restarting either server.
- When uploading a model, store metadata before calling `loader.register(...)` so the
  first registry save includes it. `get_active()` also refreshes from disk if the active
  model is loaded but its metadata cache is empty, which avoids stale cross-process state
  in the LangGraph server.
- `src.models.catalog` is the shared serializer for both `/models` responses and
  agent prompt injection. If routing metadata changes, update that serializer first
  instead of duplicating model-summary logic in API or agent code. Its
  `build_model_catalog()` path must refresh through `loader.get_active()` first,
  because LangGraph and FastAPI have separate in-memory registries.
- Routing tests should monkeypatch `src.agent.model_routing.create_llm` and return
  fake structured decisions. Do not let model-routing tests hit a live
  OpenAI endpoint.

## Test Patterns

- **Never mock XAI methods** — test with a tiny real model (`DecisionTreeClassifier(max_depth=2)` on 10 rows)
- Mock only: LLM API calls, file I/O, network requests
- Each tool gets ≥1 test: valid input, invalid input, correct return type
- API tests: `httpx.AsyncClient` against FastAPI test client
- Test files mirror `src/` structure exactly

## Common Mistakes to Avoid

1. Importing from `api/` inside `agent/` or `conv/` — breaks layer independence
2. Adding checkpointer to `graph.py` — causes double-persistence with LangGraph Server
3. Mocking SHAP/LIME in tests — hides real bugs in XAI method integration
4. Writing a colon inside a continuation line of a tool docstring's `Args:` block — `parse_docstring` reads it as a new argument and the import fails (see Tool Discovery Pattern)
5. Using `import matplotlib.pyplot as plt` in tool functions — not thread-safe, use explicit figure objects
6. Uploading categorical feature metadata or a raw CSV does not recreate training-time encoding.
   A tabular pickle must include its preprocessing pipeline, or prediction receives raw strings that
   numeric estimators such as `RandomForestClassifier` cannot consume.
7. Tabular prediction should coerce only numeric-looking values according to feature metadata.
   Keep category strings untouched so a saved `Pipeline` with `OneHotEncoder` can handle them;
   do not blanket-cast all tabular inputs to floats.
8. Do not assume classifier outputs are `0/1` indices. Some models predict labels like
   `"good"/"bad"` or `"pos"/"neg"` directly, so label resolution must use the model's
   `classes_` values or the persisted `record.classes` list.
9. Some legacy model files use `joblib.dump(...)` but still carry a `.pkl` extension.
   `pickle.load(...)` can fail on those artifacts with `STACK_GLOBAL requires str`, so
   model loading should fall back to `joblib.load(...)` for compatibility.
10. The `uploads_temp/picture_model/` bundle is a TorchScript image model: its
    `predict.py` uses `torch.jit.load(...)` on `mnist_model_scripted.pt`. That
    artifact is not pickle-compatible, so it will not work with the current
    `.pkl` upload path unless a dedicated `.pt` loader branch is added.
11. If `.pt` support is added, `restore_registry()` must use the same
    extension-aware load path as the upload route. Otherwise the model will
    load once, then disappear after restart because startup still rehydrates
    from the old pickle-only assumption.
12. The current prediction gate rejects any loaded model whose `model_type`
    is not `"classifier"`. TorchScript image models therefore need either a
    classifier-aware type detector or a persisted `model_type="classifier"`
    override, or `get_prediction()` will never reach the image branch.
13. The bundled MNIST sample in `uploads_temp/picture_model/` expects grayscale
    28x28 normalization, while `instance_store.load_tensor()` currently returns
    raw RGB tensors at the original size. TorchScript image uploads need a
    dedicated preprocessing path, not the generic image loader.
14. Keep the upload and registry design regression-ready: `artifact format`
    and `task type` should remain separate concepts so future `.pt` or `.pkl`
    regressors can use the same pipeline without forcing classifier-only
    assumptions into the loader or metadata format.
15. `sklearn.base.is_classifier()` and `is_regressor()` can raise on
    TorchScript `RecursiveScriptModule` objects because sklearn tries to read
    `__sklearn_tags__`. Model-type detection for non-sklearn objects should
    catch broad exceptions and then fall back to framework-specific heuristics.
16. Image tools must pass `record.preprocessing` into
    `instance_store.load_tensor(...)`. The generic RGB loader is fine for
    basic image smoke tests, but TorchScript image models like the MNIST sample
    rely on metadata-driven preprocessing such as grayscale conversion and
    normalization.
17. TorchScript `ScriptModule` models do not support the module hooks Grad-CAM
    requires. Keep `ImageExplainer`'s occlusion-sensitivity fallback available
    for `.pt` uploads, and use `method="auto"` from image tools so eager CNNs
    still receive Grad-CAM while TorchScript models receive a valid visual
    explanation.
18. `src.agent.tools.global_expl`, `local_expl`, and `why_not` import
    `src.xai.image.ImageExplainer` directly. If image XAI is refactored, keep
    the `ImageExplainer.explain(...)` and `global_explain(...)` contract stable
    or add a compatibility wrapper first; replacing the module with a different
    entry point creates broad merge conflicts and immediate import/test failures.
19. `get_llm_opinion()` is an auxiliary tool for text/tabular models only. The
    uploaded model prediction remains authoritative, and hybrid requests should
    sequence `get_prediction()` before `get_llm_opinion()` in the agent loop.
20. Tabular local explanation must preserve categorical columns as strings in
    the raw model input, but LIME/Kernel SHAP need a numeric explainer matrix.
    Encode categorical features for the explainer, then decode them back inside
    a wrapper `predict_fn` before calling the sklearn pipeline.
21. When using SHAP `KernelExplainer` with a sklearn `Pipeline`, pass a plain
    wrapper function instead of the bound `predict_proba` method. Recent
    sklearn/SHAP combinations can otherwise trip over `feature_names_in_` on
    the pipeline and fail before any explanation is produced.
22. Plain sklearn text pipelines containing `CountVectorizer`,
    `HashingVectorizer`, or `TfidfVectorizer` are detected as text. Custom text
    pipelines should expose a `tokenizer` marker or use the importable
    `src.models.text.TextClassificationPipeline` subclass.
23. For text models, keep the uploaded CSV ordered as `text` first and target
    second. `get_global_explanation()` currently uses the first CSV column as
    the text corpus, while `get_model_performance()` expects the remaining
    column to be the label.
24. `get_prediction()` is not classifier-only. Keep the
    classifier gate inside the image/text branches, and let tabular regressors
    return a numeric `predicted_value` plus compatibility keys such as
    `predicted_label`.
25. `get_llm_opinion()` should follow the same split as `get_prediction()`:
    text remains classifier-only, while tabular models may be either
    classifiers or regressors. For tabular regressors, keep `opinion_label`
    as a string for UI compatibility and also return numeric `opinion_value`.
26. `explain_how_to_be_that()` and `explain_how_to_still_be_this()` do not use
    `CounterfactualExplainer` for text models. They branch early into
    token-level LIME heuristics, because the numeric counterfactual engine
    builds numpy feature arrays and will break on sklearn text pipelines.
27. Text counterfactual generation also depends on spaCy's separately
    installed `en_core_web_sm` pipeline. Keep it installed and load-verified
    in `Dockerfile.backend`; installing the `spacy` Python package alone is
    not sufficient for the default NER configuration.

- Automatic model routing is per-turn: `selected_model_id` is injected into tool calls before `ToolNode` execution. Tool implementations must resolve that ID and must not use `loader.get_active()` for automatic execution.

- Empty model catalogs must still reach argument validation so clarification
  requests remain useful. TorchScript models can raise `AttributeError` or
  `TypeError` inside sklearn's `is_classifier()`/`is_regressor()` helpers;
  model-type detection must catch those errors before applying TorchScript
  heuristics.
## Image Preprocessing Contract

- `ModelMetadata.image_preprocessing` is the authoritative per-model image input contract. Its `size` is `[height, width]`; `record.preprocessing` stores the JSON-compatible form used by image tools and the model catalog.
- `load_tensor_with_info()` performs aspect-ratio-preserving letterbox padding and returns the model tensor plus `ImageTransformInfo`; keep `load_tensor()` as the tensor-only compatibility wrapper.
- Image tools must return `preprocessing_applied` and pass the original display image separately from the normalized model tensor when generating overlays. If no reliable target size is known, image-model upload must fail rather than guessing.
- `MAX_IMAGE_PIXELS` limits decoded image area. This protects the image loader independently of the model upload byte limit.
- Image training CSVs may be label-first (Kaggle MNIST) or label-last (the generic upload convention). `src.xai.image_training.load_image_training_data()` is the single adapter that validates pixel count, reshapes to NCHW, applies declared normalization, and supplies tensors to global explanations and image metrics.
- `get_model_performance()` evaluates against the uploaded training data itself, not a held-out validation/test set. Its metrics describe in-sample fit and are not enough by themselves to judge generalization or label a model good/bad; that needs held-out data and task-specific criteria.
- TorchScript image models cannot provide Grad-CAM hooks. `ImageExplainer.global_explain()` must fall back to occlusion aggregation for those models; eager CNNs should continue to use Grad-CAM.
- The default image attribution method is GEFA, not Grad-CAM: `method="auto"` (or no `method`) in `get_local_explanation` and `explain_why_not` resolves to GEFA, and the system prompt tells the model to omit `method` unless the user names one. Other methods (`"gradcam"`, `"integrated_gradients"`, `"occlusion"`, `"lime"`) are passed only on explicit user request.
- Any heatmap computed on the model tensor (GEFA, IG, Grad-CAM) is in letterboxed model-input coordinates. Before using it on an image (overlay, V-CECE `v_cece_attribution` inpainting mask), project it with `image.project_heatmap_to_original(heatmap, transform_info)`; a plain resize shifts it on non-square images.
- V-CECE (`xai/vcece.py`) reports every fallback instead of hiding it: `conceptual_edits.visually_grounded` / `grounding_note` when text-only-LLM concepts were not confirmed by GroundingDINO, and per-step `vlm_context_fallback` plus top-level `warnings` when a VLM context query failed. `_how_to_be_image` takes `variant`/`ordering` from the LLM-supplied `instance`, so it catches every exception and returns an error dict.

## Benchmark Run Gotchas (live scenario runs)

- Sklearn pipelines whose `ColumnTransformer` selects columns by name (string or list of strings) need a DataFrame, not a numpy row. `counterfactual._needs_frame()` / `_is_mixed()` route such models (and any instance with string values) to the mixed-type code paths in `explain()` and `stability_search()`; `contrastive_explain` and the why-not and how-to-still tools pass `feature_names` / `training_data` for the same reason. Training rows with NaN are dropped in `_training_frame()`.
- Image explanation tools return base64 fields (`heatmap_b64`, `overlay_b64`, `original_*_b64`). `message_utils.without_image_payloads()` strips every `*_b64` value from the tool messages before the LLM call (`TurnContext._model_request`); the stored messages and the UI keep them. Without this a large photo overflows the 131072-token context and the answer comes back blank.
- `UPLOAD_DIR` must be an absolute path, and FastAPI and LangGraph must point at the same directory (model and instance files are written by FastAPI and read by LangGraph; compose mounts `simxai_uploads` at `/app/uploads` for both). Start `langgraph dev` from the repo root (`langgraph.json` lives there) and `uvicorn` from `backend/`. FastAPI has no reload and `langgraph dev` reload is unreliable, so restart both after any backend change (kill with `taskkill /PID <pid> /T /F`).
- The LLM (gpt-oss-120b) sometimes corrupts a model UUID when it copies it into a tool call, although the prompt shows the correct ID. The guard answers `Unknown model` and the case fails. Treat it as an agent/LLM failure; do not add fuzzy ID matching.
- The agent sometimes calls an image tool before noticing that no image is attached, and on binary tabular models it sometimes answers "why not X" with `get_local_explanation`. Scenarios whose local-explanation answer is acceptable carry the capability tag `tool_equivalence_local_ok` and are reported separately, not folded into the tool-selection score.

## Limited-User Docker Deployment

- The initial Docker deployment uses the LangGraph in-memory runtime with file-backed persistence, not Redis/PostgreSQL. Run the API module directly with `python -m langgraph_api.cli --no-reload --runtime-edition inmem`; do not use `langgraph dev` in Compose.
- The agent container must use `/app` as its working directory and mount a persistent volume at `/app/.langgraph_api`, because the runtime writes relative pickle files there. Run exactly one agent container; horizontal replicas must wait for the PostgreSQL/Redis migration tracked in GitHub issue #81.

## Backend Notes (moved from root AGENTS.md)

- The 10 core XAI functions plus optional `get_llm_opinion` make 11 registered tools. Backend serves convention-based tool discovery, model CRUD, training data upload, and instance upload.
- Model-scoped documentation search (`glob_model_knowledge` / `grep_model_knowledge`) is **not** in the codebase. Do not document or call these tools as available; restoring them is a new feature. The git history (`0532392`, `6938bda`) is the reference if it is revived. The agent has no file-search tools; its only shell tool is the optional `bash` of the coding plugin.
- Title generation uses the standard AssistantUI `generateTitle` adapter pattern — a FastAPI endpoint (`POST /title`) is called after the first exchange, not a graph node. This avoids `messages/*` event leaks from internal LLM calls.
- Backend tests assume the `backend/` directory is on `PYTHONPATH`. Run them from `backend/` or use `scripts/test-backend.ps1`; invoking `pytest backend/tests ...` from the repo root causes `ModuleNotFoundError: src`.
- Image-facing tools (`get_prediction`, `get_local_explanation`, `explain_why_not`) require an explicit uploaded `instance_id`. Do not rely on a "latest uploaded image" fallback because persisted instance state can leak across sessions/tests and produce misleading modality errors.
- Transformer text attention explanations may need an eager-attention retry. Recent Hugging Face / PyTorch defaults can return no attentions under SDPA for `output_attentions=True`, so `src/xai/text.py` includes an eager fallback via `set_attn_implementation("eager")`.
- Image tools: describe letterbox padding as padding, never as cropping; image explanations may include an original-coordinate overlay. Models without a reliable target size are rejected at upload (known legacy bundles may use narrowly scoped metadata inference).

### Model Upload Inspection

- `POST /upload/inspect` is a read-only metadata suggestion path. It may deserialize a trusted `.pkl`/`.pt` artifact into a temporary file, but must not call `loader.register()`, persist `registry.json`, or activate a model.
- Inspection fields carry source/confidence information. Keep uncertain descriptions, training notes, dataset names, feature types, class labels, and image preprocessing values empty instead of presenting guesses as facts.
- Every load goes through `models/scan.py` (`loader._deserialize_model`): `GuardedUnpickler` and a guarded joblib unpickler refuse denied globals (`os`, `subprocess`, `builtins.eval`, ...) in `find_class`, before the callable can run, and `.pt` archives get their pickle members scanned. It is a deny list: a fast reject, not proof of safety, and allowed classes can still run code in their constructors. A refusal raises `UnsafePickleError` (a `ValueError`, so the routes answer 422). The joblib path uses the private `joblib.numpy_pickle` names `NumpyUnpickler` and `_validate_fileobject_and_memmap`; `tests/models/test_scan.py` fails if a joblib upgrade breaks them. If a legitimate model is refused, check `is_denied` before loosening the list. Next planned steps: quarantine plus a status field, and a sandboxed probe worker.
- `/upload/inspect` still deserializes the artifact (`inspect_model → load_model`), so it is exactly as code-executing as `/upload`; gate or sandbox both together.
- LLM client construction lives in `agent/llm_factory.py` (`create_llm()`), used by `agent/nodes.py` and `api/routes/title.py`; any per-user/BYOK LLM change goes there.

## Subagents

`SUBAGENTS_ENABLED=true` adds `task(agent, instructions, background=False)` and `task_status(task_id)` (`src/subagents/`, ADR 0015). Agent types are `src/agent/subagents/<name>/AGENT.md` (frontmatter `name`, `description`, `tools` names or globs, optional `max_model_calls`, `model`; body is the prompt); shipped `research` and `general`.

- Subagent tools are chosen by name from `registry.TOOLS` at run time, never imported; `task`, `task_status`, `render_*` and `*widget*` tools are excluded. Add a type by adding a folder; restart to pick it up.
- A subagent is a `create_agent` graph with `SubagentTurn` (prompt, model, cap) and the same `XAIToolGuard`; the parent's `model_catalog`, `active_image_id` and `context` are passed in. Keep new tools of the type out of `UNGUARDED_TOOLS` unless they have no model or FunctionSpec.
- It must run in an empty `contextvars` context (`runner._isolated`): otherwise its messages leak into the parent's stream (the `nostream` tag does not stop a nested graph).
- Background runs use the `subagent` graph in `langgraph.json` and the SDK (`LANGGRAPH_URL`, empty = in-process). Tests use `tests/subagents/fakes.py`; never a live LLM.

## Sample models

`src/models/samples.py` registers the folders in `SIMXAI_SAMPLES_DIR` (`GET`/`POST /models/samples`).
Only the standalone image sets it; `docker/standalone/build_samples.py` trains the samples at image
build time (needs network), so no `.pkl` is committed. A sample's model name is its folder name, and
`frontend/src/utils/welcome.js` matches its questions on that name. Bundle only datasets whose
license allows redistribution (`financial-phrasebank` is non-commercial).

## Settings window storage

`SIMXAI_DATA_DIR` defaults to `~/.simxai`: `simxai.json` (`llm` and `settings` sections; saved
values beat `.env`), `mcp.json` and `uploads/`. The older `config/llm.json` and `config/app.json` are
read until `simxai.json` exists. `.langgraph_api/` stays in the repo (path fixed by LangGraph). The API and the agent must see the same folder: compose mounts `simxai_data` at
`/app/data` for both, standalone uses `/data`. `tests/conftest.py` points tests at a temp folder.
