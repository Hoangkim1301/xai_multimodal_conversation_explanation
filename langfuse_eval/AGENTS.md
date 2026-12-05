# langfuse_eval — package conventions

The Langfuse-based evaluation pipeline lives here. It is a standalone Python
3.11+ package (its own `pyproject.toml`, installed editable into the repo
`.venv`); it never imports from `backend/`. The former `evaluation/` harness was removed (it stays in git history).

## Judge and report conventions (Plan 4, 2026-11-12)

- The server-side LLM-as-a-judge evaluator (answer relevance) is **Langfuse-native**: they are created
  and versioned in the Langfuse server and executed by its worker. Their
  prompt text lives in `langfuse_eval/judges/*.md` as the source of record;
  the API-created evaluators wrap that file text plus fixed variable slots.
  `langfuse_eval/judges/README.md` is the decisions/calibration record.
- A second judge, `scope_adherence`, runs only in-process (`--inprocess-judge`, score
  `scope_adherence_inproc`); it has no Langfuse-native evaluator and no calibration yet, and it is
  not a hard score. See the 2026-11-23 section of `judges/README.md`.
- `answers_well_formed` (hard score, 2026-11-23) fails when any turn that ended `ok` or `empty` has
  an empty answer, or one with more than 2 zero-width/soft-hyphen characters or 4 ellipses (the
  model sometimes degenerates into "Oops … ..." text). `final_answer_present` only checks the last
  turn. A degenerate answer passed every judge, so judges are not a substitute for this check.
- `within_budget` is a **soft** score since 2026-11-25: it is still emitted, but it is not in
  `HARD_SCORES` / `HARD_SCORE_NAMES` and the runner no longer stops a case after a budget overrun.
  The budgets (212 of 300 scenarios allow 1 call) were written around `gpt-oss-120b`, so a model that
  checks a second source failed without a worse answer. Compare models with `tool_calls_total`,
  `refused_calls` and the over-budget share instead. A guard-refused call never ran, so
  `single_model_per_turn` ignores its routed id, and `clarification_behavior` (when no
  clarification is expected) does not count a refusal that a later successful call to the same
  tool in the same turn fixed. Re-score old snapshots with `evaluate_case`; their transcripts keep
  everything needed (metadata is not in the snapshot, so load the case with
  `load_converted_scenario`).
- Ask-back cases (2026-11-25): a `clarify` turn passes when it ends with a non-empty answer and no
  *successful* tool call, so "call the tool, get `Missing required features`, then ask the user" is
  accepted (the agent never asks before calling; the guard checks only that `instance` exists).
  `clarification.forbid_tools_before_clarification: true` keeps the old strict rule (no tool call
  at all) for the older cases. `clarification.ask_about` (optional, groups of synonyms) also needs
  the answer to name each missing variable; write stems (`smok`, not `smoker`), because matching is
  a case-insensitive substring. It is folded into `clarification_behavior`, not a separate score.
- `recovered_from_error` is emitted only for guard refusals that name arguments the agent can fix
  (`missing_args` other than `chat_image`, or `type_errors`); a missing image or an ambiguous
  model needs the user and is not scored.
- Judge verdicts are categorical `true`/`false`/`unknown`. `unknown` is never
  a pass. `report.normalize_verdict` maps strings, booleans, and the NUMERIC
  1/0 form Langfuse returns for boolean scores.
- The `report` command (`simxai-langfuse-eval report --runs <run>...`) joins
  scores per experiment item: the experiment item id equals the scenario id,
  and scores are fetched with `scores.get_many(trace_id=item.trace_id)` — the
  embedded `list_items` score list does not include judge/trace-level scores
  on 4.77.0. Pass^k is computed **per model** (`group_runs_by_model` splits
  `{model}__{stamp}__r{i}` run names), then `compare_models` prints one row
  per item with one column per model.
- The task output passed to judges flows through `run.neutralize_media` —
  data URIs and base64-like runs of 200+ chars become `<media omitted>`; no
  image payload reaches a judge.
- The default hard-score set for the report is `HARD_SCORES` minus
  `CONDITIONAL_HARD_SCORES`: `recovered_from_error` is only emitted when a
  guard refusal occurred, so its absence on a clean item means "not
  applicable", not "unknown". An explicit `--hard` list can still request it.
- `rubric_hashes` fingerprints the judge prompt files (excluding README.md)
  and the report warns when they changed between compared runs; the baseline
  hashes are recorded in `langfuse_eval/judges/README.md` with the baseline
  run.
- The annotation-score ingestion path silently drops ANNOTATION-source scores
  without `configId` (worker log: "configId is required when source is
  ANNOTATION"); label updates must carry the per-judge score config id, and
  CATEGORICAL score values are strings even when the config's categories are
  numeric.

## Layout

- `src/langfuse_eval/scenario.py` — pydantic models for the new dataset-item
  schema (`DatasetCase`, `CaseInput`, `CaseExpectedOutput`, ...). All strict
  (`extra="forbid"`).
- `schemas/input_schema.json` / `schemas/expected_output_schema.json` — the
  two dataset JSON Schemas; `push` always sends exactly this file content, so
  two datasets cannot drift. Plain draft-07-compatible content **without a
  `$schema` declaration**: the Langfuse server (4.77.0) rejects the 2020-12
  meta-schema URI outright and rejects `$schema`/nested
  `additionalProperties` in combination with complex properties. Nested
  strictness is enforced by the pydantic models locally, not by the dataset
  schema.
- `scenarios/` — the case YAML files (289 now: 92 original, then the public-dataset benchmark
  numbers 101–557; 11 dropped and 12 re-pointed on 2026-11-25 when duplicate-task classifiers left the catalog). Committed. Image fixtures live in `fixtures/images/`.
- `suites/` — the per-suite manifests (including `benchmark-extra`) (`{schema_version, name,
  scenario_ids, source, required_difficulty_counts?}`). The aggregate
  manifests `nightly`/`release` are intentionally NOT converted: their
  scenario ids overlap other suites and Langfuse requires item ids to be
  unique across the whole project.
- `push.py` — validates every case (schema, project-unique ids, prompt-leak
  rule, fixture paths, suite-manifest parity) **before any write**, then
  upserts one dataset per suite (`simxai/<suite>`) with complete items.
- `langfuse_client.py` — thin client factory reading `LANGFUSE_*` env vars.

## Run commands

From the repo root:

```powershell
.venv\Scripts\simxai-langfuse-eval.exe push --dry-run
.venv\Scripts\simxai-langfuse-eval.exe push
.venv\Scripts\python.exe -m pytest langfuse_eval/tests -q
```

The default pytest temp root is broken on this
machine (a permission-denied junction); set
`PYTEST_DEBUG_TEMPROOT` to a pre-created directory outside the repo.

## Gotchas learned while building this package

- The old attachment table is carried as `metadata.attachments`
  (alias/path/media_type) because seven cases declare attachments no turn
  references and seven declare them in a different order than first-encounter;
  the lossless round-trip needs the table. `input.turns[].attachments` holds
  resolved fixture-path strings, exactly as the spec describes; `push` wraps
  them into `LangfuseMedia` using `media_type` from the table (extension
  fallback otherwise).
- Presence-mirroring: several old-schema lists appear sometimes as explicit
  empty lists and sometimes as absent keys (`required_fact_paths`,
  `forbidden_claim_types`, `forbidden_phrases`, `turn_expectations`,
  `arguments`, `hard_failures`). `convert_case` mirrors key presence from the
  raw file so the round-trip stays byte-equal in dict terms.
- `create_dataset`/`create_dataset_item` in langfuse SDK 5.2.0 are
  keyword-only; dataset items upsert by `id` (project-unique) — verified live;
  `get_dataset` returns a `DatasetClient` exposing `items`, `input_schema`
  and `expected_output_schema` (used for the drift check).
- Stored image attachments come back as `LangfuseMediaReference` objects with
  `fetch_bytes()`; the dataset `input_schema` accepts them because the
  `attachments` item type is `string | unconstrained object`.
- The Langfuse HTTP API in this build exposes no dataset deletion; a probe
  dataset `simxai/_schema-probe` (empty, junk schema) may exist and can be
  removed in the UI.
- `pip check` must stay clean; `langgraph-sdk` stays `>=0.3,<0.4`
  (root AGENTS.md rule).

## Plan 3 runner conventions (2026-11-10)

- `transcript.py` is the single turn model for both live and parity scoring;
  scoring never reads agent-side traces. Adapter A diffs thread state per turn
  (mirroring `extract_trace`'s prefix check); adapter B replays canonical
  `trace.jsonl` events. Recorded turns take `ended` from the recorded
  `turn_complete` status — in the corpus every error event co-occurs with
  `status:"error"`, so `ended == "error"` reproduces the old grader's
  `critical_crash` condition exactly. The corpus contains zero `not_executed`
  payloads; refusal shapes (tool-result status and error events) are handled
  defensively for future recordings only.
- `evaluators.py` ports the comparison helpers verbatim from
  `evaluation/src/simxai_eval/scoring/deterministic.py` (cited inline). The
  parity comparison (Task 6) reached 100% agreement over 2640 rows by two
  mapping decisions: the old tool component conflates the required-call
  subsequence with the forbidden check (the comparison compares the
  conjunction), and `hard_failures_present` derives `missing_required_arguments`,
  `wrong_modality_execution` and `execution_before_required_clarification` with
  the old grader's precise conditions (aligned-call-only), not from the coarse
  score values. Do not weaken these when new cases appear — extend the mapping
  decisions in `tests/parity-report/summary.md` instead.
- The experiment task must be **async**: `dataset.run_experiment` awaits the
  task inside its own event loop, so a sync task calling `asyncio.run` fails
  with "cannot be called from a running event loop" and the Langfuse OTel
  context would not propagate to child spans.
- `start_run` slices `dataset.items` in place because
  `DatasetClient.run_experiment` captures `data=self.items` at call time.
  Dataset item ids are unique per project across datasets — the live smoke
  reuses `simxai/smoke` sliced to one item instead of creating a probe dataset.
- The runner's LLM config (`run.runner_llm_config`) mirrors the backend's
  precedence (saved `$SIMXAI_DATA_DIR/config/llm.json` first, then
  `AGENT_MODEL`/`LLM_BASE_URL`) without importing backend code. The live smoke
  derives it from `GET /setup/status` (never returns the API key) and maps the
  `LANGFUSE_INIT_PROJECT_*` keys from `langfuse/.env` without printing them.
- `CaseTurn.duration_ms` is filled by the live runner per turn; parity replays
  leave it `None` and the `latency_ms` score sums to 0 there.

## Gotchas found by the first full live smoke (2026-11-11)

- `simxai-langfuse-eval run` must pass `evaluators=[make_item_evaluator()]` and
  `run_evaluators=[make_run_evaluator()]`; without them the experiments run but
  score nothing (the CLI omitted them until this date).
- Experiment run names carry a UTC timestamp (`{llm}__YYYYMMDD-HHMMSS__r{i}`). The
  experiment id is derived from the run name, so a same-named rerun merges into the
  earlier experiment.
- The SDK hands the task a pydantic `DatasetItem`. `model_dump` (in either mode)
  turns `LangfuseMediaReference` attachments into dicts, so `_as_mapping` reads the
  item's fields directly.
- `LangfuseMediaReference.fetch_bytes()` is synchronous; the runner accepts an
  awaitable too.
- A media reference has no path, so its upload name needs an extension derived from
  the media type; the instance route answers 422 "Unrecognized file type" otherwise.
- Image cases need the `mnist_model_scripted` model in the live catalog. Deleting it
  makes the instance upload or the model resolution fail for those cases.
- Run the whole `langfuse_eval/tests` directory in one foreground call and it can
  hang past the 10-minute tool limit; run the files one at a time to check.
- Smoke-run scores are read from the `evaluate` observations of the experiment
  items; late OTel exports can carry older runs' items with newer timestamps, so
  take the newest 23 for one run.

## Snapshots (2026-11-19)

- `simxai-langfuse-eval snapshot` exports the newest stored run of every scenario (input, full
  transcript, expected output, all scores) to `langfuse_eval/snapshots/<timestamp>.json`
  (git-ignored). Experiment items keep the whole transcript in `output`, so judges and code
  scores can be recomputed from a snapshot without running the agent. A snapshot mixes run
  times; read `snapshots/README.md` for what each local file contains.
- `run --ids a,b,c` runs only the named dataset items (use it to re-run just failed cases).
- `rejudge --snapshot <file> [--judges code,answer_relevance,scope_adherence,self_correction,ragas]
  [--ids ...] [--repeat N]` scores the stored transcripts again and writes
  `snapshots/rejudge-<stamp>.json` (scores, reasons, rubric hashes, agreement with the stored
  scores). It never runs the agent and never writes to Langfuse. Test a judge, rubric or
  judge-model change with it, not by re-running the agent. Older snapshots store
  `metadata: null`, so the `code` scorer loads the scenario file by id; `snapshot` warns about
  cases with no transcript (they cannot be re-judged).

## Self-correction cases (prefill)

- A scenario may carry `input.prefill` (user/agent/tool messages, an agent message may be
  `planted: true`) plus exactly one live turn. Only the live turn is scored; the prefill is
  stored in `transcript.prefill`, never in `transcript.turns`.
- Seeding gotchas, verified on the live server: create the thread with `graph_id`
  (`xai_agent`), write the prefill as one superstep with `as_node="agent"`; a bare thread
  fails on `update_state`, and `as_node` set to the input node writes nothing. Take the
  "before" state snapshot after seeding, or the transcript diff counts the prefill as agent
  output. `prefill.py` is the only place that adds tool-call ids.
- Tool results in a prefill are copied from a real run, never typed by hand.
- Adding fields changes the dataset JSON schemas. `push` refuses to write to a dataset whose
  stored schemas differ, so existing datasets (`simxai/smoke`, ...) need re-creating or the
  new suite must be pushed to its own dataset first.

## Retrieval evaluation (`rag_retrieval/`, issue #254)

- `simxai-langfuse-eval rag-retrieval {sync,ingest,run,report}` runs the retriever with no agent.
  Dataset `simxai/rag-retrieval` (items `rag-retrieval-<id>`) is synced from a committed question
  file; `run` refuses to start until every question of that file is in the dataset.
- Gold is page and section spans (`questions.py`), never chunk ids. A chunk matches a span when
  the document is equal and its page range overlaps the span's pages OR its section path sits
  under `section_prefix` (`"2 Calibration"` matches `"2 Calibration > 2.1 Warm-up"`, not
  `"2 Calibrations overview"`). `unanswerable` has no gold: no IR metrics, but scope leak and
  latency are still scored. nDCG uses novelty relevance (a second chunk for a covered span is not
  relevant), so it stays at or below 1.
- A configuration is an eval scope (`eval-<parser>-<chunker>`, e.g. `eval-text-structure`). `ingest`
  reuses stored markdown: same scope and parser with the same chunker is a skip, a different
  chunker is a re-chunk, and no parser or VLM call is made.
- `langfuse_eval` never imports backend code. `rag_retrieval/backend.py` starts one
  `python -m src.rag.retrieval_eval serve` process in `backend/` per run and talks JSON lines.
- Page numbers come from `<!-- page N -->` markers in the stored markdown (`core/pages.py`), so
  documents ingested before that change have no pages and only section gold can match them.
- Run-level scores: means with 1000-resample seeded bootstrap intervals, latency p50/p95, by-type
  means (`recall_at_5__<type>`, `mrr__<type>`) and ingest/index statistics from the manifest
  (`results/rag_retrieval/ingest-<scope>.json`, git-ignored). `report` recomputes intervals and the
  two-run paired comparison (exact sign-flip up to 16 questions) from the Langfuse item scores.
- The committed question set is a fixture (`rag_retrieval/fixture/`, synthetic Markdown with page
  markers, one decoy scope). The real corpus and questions come in issue #255.
- The venv resolves `langfuse_eval` to the checkout that installed it. In a git worktree, set
  `PYTHONPATH=<worktree>/langfuse_eval/src` or the worktree's new modules are not found.

## Generation evaluation (`rag_generation/`, issue #256)

- Scores for document answers, added to the existing run (no new judge model except RAGAS, which
  reuses the groundedness metric's gateway judge). Deterministic, no judge: `citation_precision`
  (valid `[n]` markers over all markers), `citation_gold_precision`, `citation_recall` and
  `citation_name_recall` (items with `gold_documents`; the last counts gold files named in the text,
  because the agent often cites by file name), `abstention_accuracy` (unanswerable),
  `false_abstention` (answerable),
  `tool_decision_correct` (`search_documents` attempted iff the expected source is the documents),
  `document_model_distinction` (false = confusion). RAGAS, opt-in: `groundedness_passages_ragas`
  (ResponseGroundedness with the passage texts as context), `context_precision_ragas` and
  `context_recall_ragas` (RAGAS 0.4.4 `ContextPrecisionWithReference` and `ContextRecall`; they need
  a reference answer). The item `input` is one plain user turn; the item is not a `DatasetCase`.
- Metric rules live in `rag_generation/metrics.py` and are the place to change them. A `[n]` marker
  matches only the passages of the latest search in its own turn, because the agent's history
  keeps only the latest search in full (older ones are one-line stubs). Abstention is a phrase
  from `ABSTAIN_PHRASES` and no `[n]` marker at all. The phrase list is a closed set: a correct
  decline worded otherwise ("doesn't say", found live on 2026-12-05) scores as an answer, so check
  the answer text before trusting an `abstention_accuracy` of 0 and extend the list with a test.
  The confusion rule uses only executed calls:
  a model-source answer with citations and no executed `get_prediction` is confused; a
  document-source answer with an executed `MODEL_TOOLS` call and no valid citation is confused.
  Refused calls (`error_kind == guard_refusal`) never ran, so they count for the decision score
  only.
- Expected output (`rag_generation/questions.py`, strict): `expected_source` (`document`|`model`),
  `answerable` (document only; `null` for model questions, where abstention is not scored),
  `gold_documents`, `reference`. A model question names its catalog model (`model`).
- Fixture: `rag_generation/fixture/questions.yaml` (10 items: 5 answerable, 2 unanswerable, 2
  plain prediction, 1 document trap, 1 model trap). Documents are the #254 corpus
  (`rag_retrieval/fixture/corpus`); model items use the benchmark `car-evaluation` model.
- Commands: `simxai-langfuse-eval rag-generation sync` (dataset `simxai/rag-generation`), then
  `run --dataset simxai/rag-generation --generation-only --generation [--generation-ragas]`.
  `--generation-only` is required for this dataset: without it the SIMXAI case scores run and emit
  `evaluator_error` on every item, and the pass rate is meaningless. Without `--generation-ragas`
  nothing calls a judge model.
- Live prerequisites: the corpus is ingested as GLOBAL documents (a model scope would not be seen
  by a run that selects no model): `python -m src.rag.retrieval_eval ingest <corpus> --scope global
  --parser text --chunker structure --manifest <file>` from `backend/`. The LangGraph process needs
  `RAG_ENABLED=true` and a warm store. The catalog needs `car-evaluation`.
- `run` honours `SIMXAI_API_URL` and `SIMXAI_LANGGRAPH_URL` (it used to hard-code
  `localhost:8001`/`8123`), so a second stack on spare ports can be targeted.
- Until #258 lands, `langgraph dev` needs `--allow-blocking`: the pgstore open calls `os.getcwd`,
  which raises `BlockingError`, and the RAG plugin is then skipped (no `search_documents` tool, so
  the agent answers without documents). The first search of a LangGraph process also opens the
  store lazily (about 7 s measured), which can exceed `RAG_TOOL_TIMEOUT_S` (10 s); the model then
  reads "timed out". Raise the timeout for a live run or warm the store first.
