# Langfuse and evaluation harness reference

> Moved out of root AGENTS.md. Read when touching `langfuse/`, `langfuse_eval/`, tracing, judges, or benchmark runs.

## Langfuse (local observability and evaluation)

- A local, pinned, localhost-only Langfuse stack lives in `langfuse/` (`compose.yaml`,
  `.env.example`, `README.md`). Generate its git-ignored `langfuse/.env` with
  `scripts/langfuse-init-env.ps1`; the script refuses to overwrite an existing file because the
  database volumes keep their old passwords. Telemetry is off and Langfuse Cloud is not used.
  ClickHouse's host ports are remapped in the compose file (9000→9100: corporate ZSATunnel
  owns host 9000; 8123→9101: the SIMXAI LangGraph Server port) — nothing in the stack uses
  the host side.
- Agent tracing is opt-in: `backend/src/agent/tracing.py` returns no handler unless
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` (or `LANGFUSE_BASE_URL`) are all
  set, and a missing `langfuse` package or a failing handler only logs a warning. `graph.py`
  exports `with_tracing(builder.compile())`; the result must stay a `CompiledStateGraph`
  (`tests/agent/test_tracing.py` pins this). The `langfuse` SDK (v5) needs Python 3.11 or newer
  (`langchain-core>=1` and `openai>=1.0`, both already backend deps) and is the `tracing` extra
  of `backend/pyproject.toml`.
- Import `langfuse` only in `agent/` and `api/` (and the evaluation package), never in `xai/` or
  `conv/`.
- Server-run tracing runs on `langgraph-api` 0.20.3 with `langgraph` 1.3.3 and `langgraph-sdk` 0.4.x
  (upgraded 2026-12 from the EOL 0.10.0 / 1.2.0 / 0.3.x; `pip check` shows no langfuse conflict).
  Keep `langgraph` and `langgraph-sdk` upgraded together: `langgraph` caps the SDK range. On Windows,
  stop `langgraph dev` with `taskkill /PID <pid> /T /F`: `Stop-Process` leaves orphaned
  `multiprocessing.spawn` worker children that keep serving port 8123 with the old app, and they
  also lock `.venv\Scripts\langgraph.exe` so `pip install --upgrade langgraph-cli` fails with
  WinError 32. Stop every `langgraph dev` before upgrading.
- Spike results and the open questions they answered are in `langfuse/SPIKE-NOTES.md`. The design
  decisions are recorded in `docs/adr/0001`-`0005` and `langfuse_eval/judges/README.md` (the
  original design spec was a local, git-ignored file and no longer exists).
  Labels reach traces via run metadata (`langfuse_session_id` becomes the Langfuse Session;
  both `metadata=` and `config={"metadata": ...}` work); unlabeled runs get no session.
- The `langfuse_eval/` package (own `pyproject.toml`, Python 3.11+, editable-installed as
  `simxai-langfuse-eval`) holds the Langfuse dataset pipeline: `push` (validates everything, then idempotently
  upserts one dataset per suite `simxai/<suite>` with dataset-item ids = scenario ids, which must
  be unique across the whole Langfuse project). See `langfuse_eval/AGENTS.md` for package
  conventions and the server quirks it works around (draft-07-compatible dataset schemas without
  `$schema`, no nested `additionalProperties`, no dataset-delete endpoint). The old `convert`
  and parity-golden tooling was removed together with `evaluation/`.

- The official Langfuse CLI is `@langfuse/cli` (npm, generated from the OpenAPI spec,
  `npx @langfuse/cli api <resource> <action>`). There is no Python-SDK CLI; the Python venv
  only exposes our own `simxai-langfuse-eval`. The CLI authenticates via
  `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` (+ `LANGFUSE_HOST`) and works against the
  self-hosted server. Its bundled spec snapshot (4.71.0) trails the server (4.77.0), so the
  newest endpoints may be missing — fall back to the raw client in
  `langfuse_eval/langfuse_client.py` for those. Use the CLI for ad-hoc probing/debugging
  (e.g. the managed-evaluator catalog: `api evaluators`, `api evaluation-rules`); the
  programmatic pipeline stays on the langfuse SDK, and the CLI is not a package dependency.
  Verified on 4.77.0: `api health get` → `{"status": "OK", "version": "4.77.0"}`; both package
  names (`@langfuse/cli` and unscoped `langfuse-cli`) resolve; `--curl`/`--json` flags work.
  Evaluators and evaluation rules are fully creatable via API on self-hosted (`evaluators`
  `create` supports `llm_as_judge` with prompt/structured `outputDefinition`/`modelConfig` and
  `code` with `sourceCode`; spec lists PYTHON and TYPESCRIPT runtimes — the "TS-only locally"
  spike note is unverified for 4.77 and needs a live probe). `evaluation-rules create` uses
  filter + `sampling` + `evaluator-assignments` and selects experiment datasets via a
  `datasetId` filter; create calibration rules **inactive**. LLM-as-judge evaluators run
  server-side and need a project LLM connection (`llm-connections upsert`); the project's list
  starts empty, as do evaluators/evaluation-rules/score-configs. The self-hosted 4.77 UI
  (Evaluators, New evaluator) does offer a 26-template gallery (Correctness, Answer
  Groundedness, Answer Relevance, Context Precision, Context Recall, Rule Adherence ...), so
  check it before writing a custom judge; it has no tool-call or goal-accuracy template
  (those come from RAGAS). The installed Agent Skill
  (`~/.agents/skills/langfuse`, official `langfuse/skills` repo) has matching references:
  `judge-calibration.md` (5-phase: inactive rule → calibration dataset `judge-calibration/<judge-name>`
  → Experiments-SDK run with exact-match Boolean evaluator → ≥85% accuracy target → deploy with
  `production` label), `error-analysis.md`, `ci-cd.md` (`langfuse/experiment-action`).

## Langfuse Runner (Plan 3, langfuse_eval)

- The Langfuse runner stack lives in `langfuse_eval/` (`transcript.py`,
  `runner.py`, `evaluators.py`, `run.py`, `run_evaluators.py`).
  It drives the real SSE path per dataset item (`simxai-langfuse-eval run`),
  builds the per-turn transcript from final thread state, computes the
  deterministic code scores, and starts k experiments (`{llm}__{date}__r{i}`,
  `max_concurrency=1`, pinned dataset versions). See `langfuse_eval/AGENTS.md`
  for package conventions.
- The live smoke test is opt-in (`SIMXAI_RUN_LIVE_SMOKE=1`) and derives its LLM
  config from `GET /setup/status`; it reuses `simxai/smoke` sliced to one item.
  A live verification still requires a configured, *chat-capable* LLM endpoint —
  endpoint reachability (`/models` 200) does not prove chat availability.
- Stop `langgraph dev` only with `taskkill /PID <pid> /T /F`; `Stop-Process`
  leaves orphaned `multiprocessing.spawn` workers serving stale port 8123.

## Langfuse Judges (Plan 4, langfuse_eval)

- The server-side LLM-as-a-judge evaluator (answer relevance) is Langfuse-native (created via the
  public API, executed by the Langfuse worker through the `simxai-judge` LLM
  connection, model `glm-5.3-flash` until 2026-11-15, then `deepseek-v4.1-flash`; `glm-5.3-flash` is stopped); their prompt sources live in
  `langfuse_eval/judges/*.md` and the decisions/calibration record in
  `langfuse_eval/judges/README.md`. The 2026-11-12 calibration ran against
  human labels on `glm-5.3-flash` (zero false passes; groundedness re-approved provisionally with
  rubric r9 after a deep-dive adjudication — its live verification is pending
  the next live run). It is attached to the live evaluation rule; the DeepSeek
  switch was calibrated with the user on `deepseek-v4-pro` (numbers not kept, see the judges README). The in-process judges (`run --groundedness-judge`, `--completeness-judge`, `--self-correction-judge`)
  use `deepseek-v4-pro` with tool descriptions, call arguments and the model catalog as evidence (retrying gateway 529s), never the system
  prompt; see the 2026-11-17 section of the judges README.
- The judge score join is per experiment item: `experiment_item_id` equals the
  scenario id, and scores are fetched with `scores.get_many(trace_id=...)` —
  the embedded `list_items` scores exclude judge/trace-level scores on 4.77.0.
  Pass^k is computed per model in `report.py`; the `report` CLI command
  compares models side by side. Release gating is manual (CI gate skipped —
  the stack is not reachable from hosted runners).
- The gateway hostname `api.siemens.com` resolves into the corporate CGNAT
  range, so Langfuse's SSRF check needs
  `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST=api.siemens.com` in
  `langfuse/.env`. ANNOTATION-source score updates must carry a `configId`
  (the ingestion silently drops them otherwise) and CATEGORICAL values are
  strings even when the config's categories are numeric. See
  `langfuse_eval/AGENTS.md` for the full judge conventions.

## Agent Evaluation Harness

- The harness (`langfuse_eval/`) is a read-only observer of the normal app. Start the frontend, FastAPI and LangGraph services with `scripts/start-system.ps1`, upload/select the benchmark models in the app, then run `simxai-langfuse-eval run`. It never creates, replaces or deletes models or datasets.
- Uploaded model UUIDs are normalized to scenario aliases; the agent still chooses the model itself, and wrong routing fails the case. Service health alone does not prove the graph can call the LLM.
- Scenario files in `langfuse_eval/scenarios/` are named `NNN-<slug>.yaml` (number first) but the `id:` inside is `<slug>-NNN`; look cases up with `scenario_file()` / `load_converted_scenario()` in `langfuse_eval/scenario.py`.
- Image cases attach files from `langfuse_eval/fixtures/images/`; `push` checks every attachment path exists.
- The opt-in agent-only LLM proof is `backend/tests/agent/test_agent_only_llm_poc.py`; it needs no uploaded model and is skipped unless `SIMXAI_RUN_AGENT_ONLY_LLM_POC=1` is set.

## Retrieval evaluation (#254)

- Retrieval only, no agent: `simxai-langfuse-eval rag-retrieval sync|ingest|run|report`. Full
  conventions are in `langfuse_eval/AGENTS.md`; the design is `docs/plans/document-rag.md` section 4.
- Corpus setup, one eval scope per configuration (the rag-postgres store must be running and
  `RAG_DATABASE_URL`, `RAG_EMBED_MODEL` and the LLM endpoint must be set):
  `rag-retrieval ingest <dir> --scope eval-<name> --parser text|pdfplumber --chunker fixed|structure`.
  `--parser vlm` calls the VLM per page, so re-chunking a stored document is the cheap path.
- Runs: `rag-retrieval run --scope eval-<name> --retriever dense|tsvector|bm25|hybrid --reranker none
  --top-k 10`, then `rag-retrieval report --runs <run1>,<run2> --out <file.md>` for the Markdown
  tables and a paired comparison of the two runs.
- The committed `rag_retrieval/fixture/` set is a 6-question synthetic fixture; it is not the
  evaluation set. The real corpus (`rag_retrieval/corpus.yaml`, PDFs fetched and git-ignored) and
  its LLM-drafted, code-validated questions (`questions.yaml`, human-verified subset) are issue
  #255; see the "Real corpus and questions" section of `langfuse_eval/AGENTS.md`.

## Generation evaluation (document answers, #256)

- Dataset `simxai/rag-generation` from `rag_generation/fixture/questions.yaml`: `simxai-langfuse-eval
  rag-generation sync`, then `run --dataset simxai/rag-generation --generation-only --generation`
  (deterministic scores, no judge model) and optionally `--generation-ragas` (RAGAS groundedness
  over the retrieved passages, context precision and recall; needs `LLM_BASE_URL`, `LLM_API_KEY`).
- The documents must be ingested as global documents and the LangGraph server needs
  `RAG_ENABLED=true`; the full rules, the metric definitions and the #258 blocking-call workaround
  (`langgraph dev --allow-blocking`) are in `langfuse_eval/AGENTS.md`.
- Live check (2026-12-05, private stack on spare ports): the warm-up question calls
  `search_documents` and answers from the handbook, but cites the file by name, so marker-based
  citation recall is 0 while `citation_name_recall` is 1. Read both before judging a citation.

## Pipeline location

The benchmark and evaluation pipeline lives in `langfuse_eval/` (scenarios in
`langfuse_eval/scenarios/`, suites in `langfuse_eval/suites/`, image fixtures in
`langfuse_eval/fixtures/`). The former `evaluation/` harness was removed; it stays in git
history. It is an external black-box observer of the normal application, so it does not
require `routes/explain.py` or production instrumentation. What-if scenarios use
`get_prediction` with a modified instance; a live run needs a reachable configured LLM
endpoint plus the exact uploaded model catalog declared by the scenarios.
