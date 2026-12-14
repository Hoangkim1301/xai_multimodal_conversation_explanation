# langfuse_eval â€” package conventions

The Langfuse-based evaluation pipeline lives here. It is a standalone Python
3.11+ package (its own `pyproject.toml`, installed editable into the repo
`.venv`); it never imports from `backend/`. The former `evaluation/` harness was removed (it stays in git history).

## Judge and report conventions (Plan 4, 2026-11-12)

- The server-side LLM-as-a-judge evaluator (answer relevance) is **Langfuse-native**: they are created
  and versioned in the Langfuse server and executed by its worker. Their
  prompt text lives in `langfuse_eval/judges/*.md` as the source of record;
  the API-created evaluators wrap that file text plus fixed variable slots.
  `langfuse_eval/judges/README.md` is the decisions/calibration record.
- XAI scenario judges, one flag each, none on by default (2026-12-08): `--groundedness-judge`
  (`groundedness_langfuse`, `gallery_xai.py`), `--completeness-judge` (`completeness`, our own
  judge: `completeness.py`, prompt `judges/completeness.md`) and `--self-correction-judge`
  (`self_correction`, emitted only for scenarios with a `prefill`; prompt
  `judges/self_correction.md`). `rejudge --judges` takes `code,groundedness,completeness,
  self_correction`. `correctness_langfuse` and `relevance_langfuse` are no longer scored on XAI
  scenarios (the tool result is the reference; completeness covers unanswered asks); they stay in
  `gallery_judges.py` for MMDocRAG. `expected_answer` was removed from every scenario file and
  from `TurnExpectation`; `action` and `turn_index` stay, because the deterministic scores read
  them. The earlier judges (`answer_relevance`, `scope_adherence`, the RAGAS `groundedness_ragas`
  and `goal_accuracy_ragas` XAI scorers, `correctness_inproc`) and their flags
  (`--inprocess-judge`, `--ragas-judge`, `--gallery-judge`) were removed; `judges/README.md`
  keeps their history. None of the three is a hard score. The SIMXAI paper-protocol judges
  (`--simxai-judges`) are separate and unchanged.
- `completeness`: per turn the judge lists the distinct asks in the user message and marks each
  covered or not (an explicit, reasoned decline counts as covered). Turn score = covered / asks,
  scenario score = mean, `completeness_turn_<n>` for multi-turn scenarios. On a `clarify` turn
  (since 2026-12-09) the judge also gets `clarification.ask_about` as `<missing_input>`, and the
  ask is covered only when the reply asks for that specific input without guessing. Skipped:
  empty or missing answers, messages with no ask. A judge failure gives no score and a
  line in the reasons log.
- Deterministic scores (since 2026-12-09, `evaluators.py`): `required_tools_called` and
  `arguments_correct` (the parsing aspect; the only hard scores, so `pass_rate` means both pass),
  `clarification_behavior` (soft; restored 2026-12-09: no tool call before asking on a clarify turn,
  the answer names every `ask_about` group, no question when none is needed), `within_budget`
  (soft), `latency_ms` and `tokens_total`. `tokens_total` sums
  `usage_metadata.total_tokens` of every AI message a turn produced (`CaseTurn.tokens_total`, set
  from the thread state in `transcript.py`); it counts the agent's calls only, not the judges', and
  is absent for transcripts without usage (old snapshots, timed-out turns). Every other
  deterministic score (`single_model_per_turn`, `forbidden_tools_avoided`,
  `final_answer_present`, `answers_well_formed`,
  `no_repeated_failed_call`, `recovered_from_error`, `required_facts_present`,
  `forbidden_phrases_absent`, `no_secret_exposure`, `tool_overreach`, `redundant_calls`,
  `tool_calls_total`, `refused_calls`) and `hard_failures_present` were removed. The bullets below
  that describe them are history. The scenario fields only those scores read were then deleted
  from the models and the scenario YAMLs (2026-12-09; the 236 legacy scenarios outside `multiturn_benchmark_ids.txt` were deleted the same day, so `scenarios/` holds exactly the 341 benchmark cases): `hard_failures`, `required_fact_paths`,
  `forbidden_claim_types`, `forbidden_phrases`, `source_tool`, `acceptable_alternatives`,
  `metadata.tool_fixture`, `legacy_repetitions`, `execution_profiles`, `source`.
  `schemas/*.json` still list them (the dataset schema is compared on push, so editing it means
  re-creating datasets); items that omit them stay valid. `forbidden_tools` stays (checked by
  `push`), as do `clarification`, `action` and `turn_index` (read by `clarification_behavior` and
  the completeness judge).
- `answers_well_formed` (hard score, 2026-11-23) fails when any turn that ended `ok` or `empty` has
  an empty answer, or one with more than 2 zero-width/soft-hyphen characters or 4 ellipses (the
  model sometimes degenerates into "Oops â€¦ ..." text). `final_answer_present` only checks the last
  turn. A degenerate answer passed every judge, so judges are not a substitute for this check.
- Model scope (2026-12-08): `runner.run_case` sends `available_model_ids` (the scenario's resolved
  `input.models`) in the run context, so the agent sees only the correct model(s); the other uploaded
  models stay out of its catalog and prompt. The `model_correct` score and the `wrong_modality_execution`
  hard-failure kind (both compared the routed id with `selected_model_id`) were removed, since the paper
  does not require the check and a wrong model can no longer be reached. `selected_model_id` stays in the
  scenario schema as data. Old snapshots still carry `model_correct`; the report ignores it.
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
  and scores are fetched with `scores.get_many(trace_id=item.trace_id)` â€” the
  embedded `list_items` score list does not include judge/trace-level scores
  on 4.77.0. Pass^k is computed **per model** (`group_runs_by_model` splits
  `{model}__{stamp}__r{i}` run names), then `compare_models` prints one row
  per item with one column per model.
- The task output passed to judges flows through `run.neutralize_media` â€”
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

## System prompt versions (2026-12-09)

- The agent reads Langfuse prompt `simxai-system-prompt` by label (`production` by default, local
  `SYSTEM_PROMPT` as fallback). To compare a candidate (for example a shorter prompt):
  `simxai-langfuse-eval prompt-push langfuse_eval/prompts/system-prompt-simple.md --label simple`, then
  `run --dataset <d> --prompt-label simple` and again without the flag (or `--prompt-label production`),
  then `report --runs <both runs>`. The label goes into the run name (`model@label__stamp__r1`), so
  `report` shows one column per prompt; run metadata has `prompt_label`. Traces link to the prompt
  version through the existing `langfuse_prompt` metadata.
- `prompt-push` refuses `production` without `--allow-production`, a label with `__` (it would break
  the run-name parsing) and a file without the `{{model_catalog}}` slot. Candidate texts live in
  `langfuse_eval/prompts/` (source of record, like `judges/*.md`); `system-prompt-simple.md` keeps
  every rule of the local prompt in about half the size (about 2k vs 3.5k tokens), plus one intro sentence asking for a natural, everyday tone for non-technical readers (no
  step-by-step style rules, on purpose); about 2k tokens, push it as `--label simple`. Judge it on
  `completeness` and `groundedness`, and read some answers by hand: the code scores do not measure
  readability.
- An explicit label never falls back to the local prompt: a missing label or unreachable Langfuse
  fails the model call, so a run cannot be scored under the wrong prompt name. `prompt_label` is a
  field of the backend `XAIContext`.
- Compare with the same model, scenario set and `--repeat`; read `tokens_total` (input tokens fall
  with the prompt) next to `required_tools_called`, `arguments_correct` and the judges. The
  production prompt in Langfuse may differ from the local `SYSTEM_PROMPT`; check it in the UI before
  reading a difference as an effect of the shortening alone.

## Layout

- `src/langfuse_eval/scenario.py` â€” pydantic models for the new dataset-item
  schema (`DatasetCase`, `CaseInput`, `CaseExpectedOutput`, ...). All strict
  (`extra="forbid"`).
- `schemas/input_schema.json` / `schemas/expected_output_schema.json` â€” the
  two dataset JSON Schemas; `push` always sends exactly this file content, so
  two datasets cannot drift. Plain draft-07-compatible content **without a
  `$schema` declaration**: the Langfuse server (4.77.0) rejects the 2020-12
  meta-schema URI outright and rejects `$schema`/nested
  `additionalProperties` in combination with complex properties. Nested
  strictness is enforced by the pydantic models locally, not by the dataset
  schema.
- `scenarios/` â€” the case YAML files (289 now: 92 original, then the public-dataset benchmark
  numbers 101â€“557; 11 dropped and 12 re-pointed on 2026-11-25 when duplicate-task classifiers left the catalog). Committed. Image fixtures live in `fixtures/images/`.
- `suites/` â€” the per-suite manifests (including `benchmark-extra`) (`{schema_version, name,
  scenario_ids, source, required_difficulty_counts?}`). The aggregate
  manifests `nightly`/`release` are intentionally NOT converted: their
  scenario ids overlap other suites and Langfuse requires item ids to be
  unique across the whole project.
- `push.py` â€” validates every case (schema, project-unique ids, prompt-leak
  rule, fixture paths, suite-manifest parity) **before any write**, then
  upserts one dataset per suite (`simxai/<suite>`) with complete items.
- `langfuse_client.py` â€” thin client factory reading `LANGFUSE_*` env vars.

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
  keyword-only; dataset items upsert by `id` (project-unique) â€” verified live;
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
  `turn_complete` status â€” in the corpus every error event co-occurs with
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
  score values. Do not weaken these when new cases appear â€” extend the mapping
  decisions in `tests/parity-report/summary.md` instead.
- The experiment task must be **async**: `dataset.run_experiment` awaits the
  task inside its own event loop, so a sync task calling `asyncio.run` fails
  with "cannot be called from a running event loop" and the Langfuse OTel
  context would not propagate to child spans.
- `start_run` slices `dataset.items` in place because
  `DatasetClient.run_experiment` captures `data=self.items` at call time.
  Dataset item ids are unique per project across datasets â€” the live smoke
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
- `rejudge --snapshot <file> [--judges code,gallery,self_correction]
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
  markers, one decoy scope). The real corpus and questions are issue #255 (below).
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

  `PYTHONPATH=<worktree>/langfuse_eval/src` or the worktree's new modules are not found. Do not
  add `-I` to those commands: it ignores PYTHONPATH and loads the installed checkout instead.

### Real corpus and questions (issue #255)

- `rag_retrieval/corpus.yaml` pins 11 documents (SIMXAI, the project's paper, from
  `documents/`, plus 10 arXiv papers). `rag-retrieval fetch-corpus [--local-dir DIR] [--record]`
  downloads into `rag_retrieval/corpus-pdf/` (git-ignored) and checks sha256. `--record` pins the
  hash of entries with `sha256: null`; pin only after a human has checked the download.
- GEFA: the ICML 2025 paper (`cai25a`) has no arXiv entry under its title. The corpus uses the
  arXiv preprint 2308.09381 by the same first author, which introduces the GEFA method. Keep or
  replace it is a human decision.
- The VLM parses at most 25 pages per PDF. The ingest directory is a copy with longer PDFs
  trimmed (`results/rag_retrieval/corpus-ingest/`, pypdf in a throwaway venv, not a project
  dependency). Only `sanity_checks.pdf` (30 pages) was trimmed.
- `python -m src.rag.retrieval_eval ingest` prints one stderr line per parsed page now. Re-ingest
  of a VLM scope is a skip; never re-parse. `python -m src.rag.retrieval_eval export --scope S
  --out-dir D` writes the stored markdown of one scope (the parse the index was built from) for
  question authoring.
- Questions are drafted by an LLM (`rag-retrieval draft-questions`, OpenAI-compatible endpoint
  from the repo `.env`, `AGENT_MODEL`), then `rag-retrieval build-questions` decides everything
  that matters in code (`authoring.py`): the evidence quote must occur verbatim in its document,
  gold pages come from the page markers and the section path from the heading stack, and the
  type shape is checked. Candidates the LLM marks `unanswerable` are checked for key terms that
  the corpus contains. A closed-book LLM answer that overlaps the evidence rejects a question as
  trivially answerable. The LLM output is never gold.
- `questions.yaml` items carry `evidence`, `drafted_by` and `verified` (default false). Only
  `rag-retrieval verify-apply <filled verification_sheet.md>` sets `verified`; nothing else may.
  The run description reports how many questions are verified.
- The chat endpoint (qwen-3.8-27b) spends its whole token budget on reasoning unless
  `reasoning_effort: low` is sent; with the default it returns empty content. The drafting client
  sends it. One window takes about 2.5 min at 4 workers; a read timeout can still happen.
- `draft-questions --pass-two` writes `candidates-pass2.json` with per-type quotas skewed to table,
  unanswerable and cross_document. `build-questions` reads every `candidates*.json` in
  `results/rag_retrieval/` and caches closed-book answers in `closed-book-cache.json`.
- Unanswerable questions are the hard type: most are rejected because their key terms already
  occur in the corpus. Expect a shortfall; do not relax the key-term check to fill the quota.
- `draft-questions --pass-three` drafts unanswerable questions only (no pairs) into
  `candidates-pass3.json` (`--out` for another file, e.g. `candidates-pass3b.json`). Its prompt
  offers names from `drafting.ENTITY_POOL` that no corpus document contains (`absent_entities`).
  Yield is low: pass three gave 8 accepted of 80 drafts, a second run gave 2 of 80. Almost all
  rejections are "key terms appear in the corpus": the drafter still uses generic words that
  occur in the papers (SHAP, LIME, score, dataset, explanation, compare).
- `build-questions` keeps the id and `verified` flag of any question already in `questions.yaml`
  (matched by text); new questions take the next free number of their type. Ids are stable across
  rebuilds, so a rebuild cannot silently reset a verified flag.
- `rag-retrieval sync` defaults to the fixture file. Always pass `--questions
  rag_retrieval/questions.yaml` for the real dataset; a bare `sync` upserts the six fixture items
  into `simxai/rag-retrieval` (issue #255 follow-up, 2026-12-05: removed by hand with
  `client.api.dataset_items.delete`).
- `results/rag_retrieval/` (git-ignored) does not travel with a git worktree. Copy `corpus-md/`,
  `candidates*.json` and `closed-book-cache.json` from a checkout that has them; `build-questions`
  then needs no LLM call for questions already in the cache.

### Ablation runs (issue #255, 2026-12-05)

- The ablation results are in `rag_retrieval/ablation_results.md` (committed). Its headline:
  reranking with `qwen3-reranker-0.6b` lowers Recall@10 from 0.919 to 0.806 on the hybrid
  retriever; structure chunking beats fixed (+0.18 Recall@10) only when reranked.
- A new chunker arm needs its stored markdown under the new scope before `ingest`. `ingest` only
  re-chunks a file that is already stored under the same scope and parser; with no stored record
  it parses the PDF again (VLM calls). The fixed arm was made by copying the `rag_documents` rows of
  `eval-vlm-structure` to `eval-vlm-fixed` (same parser, new `document_id`) and then running
  `ingest --chunker fixed`: 11 re-chunked, 0 VLM calls, 22 s (embedding only).
- `RAG_RERANKER_TIMEOUT_S` defaults to 5 s. A slower reranker call is skipped without an error in
  the scores; the tool result says `rerank skipped`. Set a larger value for an eval run, and check
  the modes (`retrieve` replies' `mode`). One reranked config (`bm25` plus endpoint) had a 503 on
  1 of 123 questions when re-checked; per-item skips are not recorded as a score yet.
- The backend reads its settings from `.env` in its working directory (`backend/`), which the
  worktree does not have, so `LLM_*`, `RAG_DATABASE_URL`, `RAG_EMBED_MODEL` (`bge-m3`, the index
  profile) and the reranker variables must be in the process environment for `rag-retrieval
  ingest` and `run`. A profile mismatch is refused, so a wrong `RAG_EMBED_MODEL` fails loudly.
- The `ingest` CLI accepts `--parser text`, but the backend's `build_parser` only knows `vlm` and
  `pdfplumber`, so `text` fails on any PDF. Use `pdfplumber` for text-parsed PDFs.
- `report --verified-only` restricts the tables to questions with `verified: true` and labels the
  subset. Only 28 of the 36 verified questions are answerable (factual 8, table 6, multi_section 8,
  cross_document 6), so the subset's intervals are wide.
- Paired p-values from `report` are not corrected for the number of comparisons.

### Agent-level retrieval (`agent-run`, `agent-report`, issue #259)

- `rag-retrieval agent-run` runs the real agent graph in a backend subprocess
  (`rag_retrieval/agent_driver.py`, cwd `backend/`). The only eval hook is a wrapper on
  `src.rag.service.retrieve` inside that process: it forces the search scope to
  `eval-vlm-structure` and records every ranked chunk. Production code is not changed.
  `--single-query` writes the baseline (one raw query, hybrid, top 10, no agent) through
  `RetrievalServer`; it reproduces the #255 hybrid row (R@10 0.919, MRR 0.705).
- The agent run writes JSONL to `results/rag_retrieval/agent-search-log.jsonl` (git-ignored). It
  resumes: question ids already in the log are skipped. Each question has its own thread and
  timeout (300 s); a timeout or failure becomes a record, not a crash.
- The agent's `search_documents` returns `RAG_TOP_K` chunks (production default 5). The eval run
  sets 10 to match the single-query budget, so this is not the production top-k. The model is shown
  only `shown` of the retrieved chunks (the 1500-token tool budget cut 6 to 7 of 10 in the smoke
  run). Scores use the retrieved list; `shown` is logged for the behaviour table.
- Tracing is off for the eval subprocess (the `LANGFUSE_*` variables are blanked), and
  `RAG_TOOL_TIMEOUT_S` is raised to 60 s so a cold store open is not scored as a tool failure.
- Environment: `RAG_DATABASE_URL` (the `eval-db.env` of the other worktree), `LLM_*` and
  `AGENT_MODEL` must be in the process environment; the main `.env` holds no `RAG_*` keys. Never
  print values; `agent-run` names only the missing variables.
- Scoring is offline (`agent_retrieval.py`): RRF k = 60 over the turn's searches, order of
  appearance, and the order-free union. `MRR` in the budget table is MRR@10; the full-context
  table reports uncapped MRR and nDCG. Hit@k (any gold span covered) and Recall@k (share of gold
  spans covered) differ only on multi-span questions.
- Behaviour from the 107-question partial run: searches per turn 1 to 29 (mean 3.7); one turn made
  29 searches. Some turns time out at 300 s with 0 searches. Plan for runs of about an hour, and
  check the record count before reporting.
- A long background run can be killed by the host when memory is short
  ("stopped because the system is running low on memory"). The JSONL log survives and `agent-run`
  resumes, so restart it with the same `--out` and do not treat the partial log as a full run.

### Public benchmark: MMDocRAG (`rag_retrieval/mmdocrag.py`, issue #260, phase A)

- Source: `MMDocIR/MMDocRAG` on Hugging Face, Apache-2.0 (Dong et al., 2025, arXiv 2505.16470).
  Cite the paper in any write-up; the licence text travels with the dataset. Nothing from it is
  committed except aggregate tables (`rag_retrieval/mmdocrag_results.md`).
- `simxai-langfuse-eval mmdocrag fetch` downloads `evaluation_15.jsonl` (2,000 rows) and
  `doc_pdfs.zip` (220 PDFs, 14,763 pages, 6 to 844 pages each) into `rag_retrieval/mmdocrag-data/`
  (git-ignored) and checks the pinned sha256 and size. `mmdocrag sample` writes `questions.yaml`
  (git-ignored), extracts only the sampled PDFs into `mmdocrag-data/pdfs/` (the directory is
  emptied first, because the ingest reads every PDF in it) and `sample.json`.
- Domains are general (research reports, academic papers, financial reports, guidebooks,
  brochures, laws, news), not XAI. Sampled documents: 6 of them, 178 pages in all.
- Format: a row names `doc_name` (the PDF stem, the zip member is `doc_pdfs/<doc_name>.pdf`) and
  `gold_quotes` (ids into `text_quotes` and `img_quotes`). Every gold quote has a `page_id`.
  **`page_id` is 0-based.** Checked on the PDFs: 47 of 64 text quotes sit on the page at index
  `page_id` and none on `page_id - 1`; every gold `page_id` is below its page count. The PDF page
  is `page_id + 1`, which matches the VLM parse markers (numbered from 1). Quotes of type `table`
  (1,596 gold quotes) and `image` (1,635) are on pages too, so the gold is page-level for all.
- Mapping rule (`question_entry`): one page span per distinct gold page (`document` = the PDF
  file name, `page_start` = `page_end` = PDF page). The chunks are then scored by the existing
  `span_matches` (page overlap, no section gold). Type: `table` if any gold quote is a table;
  `multi_section` if the gold spans two or more pages; otherwise `factual` (a text or figure page).
  No `cross_document` items, since every question names one document. `evidence` holds the
  benchmark's text of the text-type gold quotes, not checked against the PDF. `verified` stays
  false and `drafted_by` is `mmdocrag-gold`: the gold is the benchmark's, not this project's check.
- Sample (`select_sample`): the questions are put in a seeded order (`SAMPLE_SEED` = 260, the
  issue number, fixed before the dry run); a question is taken when its document is already in or
  its pages fit the VLM budget; the sample stops at 100. The budget is 60 minutes at
  `SECONDS_PER_PAGE` = 3538 s / 178 pages = 19.9 s per page (the 11-document corpus ingest of
  ablation section 4; the 178 pages are 160 arXiv pages after the sanity_checks trim plus the
  18-page SIMXAI paper, counted from the PDFs). The estimate is printed before the ingest. Other
  seeds give 22 to 94 questions, because one 112-page document can take most of the budget.
- Ingest and runs reuse the existing commands: `rag-retrieval ingest <mmdocrag-data/pdfs>
  --scope eval-mmdocrag-vlm-structure --parser vlm --chunker structure`, then `rag-retrieval sync
  --questions <questions.yaml> --dataset simxai/rag-retrieval-mmdocrag` and `run --dataset ...`.
  `sync` and `run` take `--dataset`; the default stays `simxai/rag-retrieval`. Items are
  `rag-retrieval-mmdoc-<id>`, unique in the project.
- The run description says "N of M questions verified (checked against the PDFs by an LLM ...)"
  for every dataset. For MMDocRAG N is 0; read that line as the count only.
- `fetch` uses the OS trust store (`truststore`, in the project venv) when present: on the
  project's Windows machines a corporate CA makes httpx's bundled certifi fail with
  CERTIFICATE_VERIFY_FAILED. Use the same venv for `fetch`.
- The loader splits lines on `"\n"` only. `str.splitlines` breaks rows on raw U+2028 and form
  feed characters inside the JSON text (a real row failed on line 1677).
- Use `evaluation_15.jsonl` (smaller candidate pool). `evaluation_20.jsonl` has the same 2,000
  questions, documents and gold pages (compared for every row, 2026-12-06), with 20 candidate quotes.

### MMDocRAG generation (`rag_generation/mmdocrag*.py`, issue #260, phase B)

- Gold answer: the benchmark's `answer_short`, written as `reference` in `questions.yaml` and as
  `expected_output.reference` of the NEW dataset `simxai/rag-generation-mmdocrag` (items
  `rag-generation-mmdoc-NNNN`). The retrieval dataset `simxai/rag-retrieval-mmdocrag` is untouched.
  `answer_interleaved` (long form) is not used.
- Fixed settings: RAG on, scope `eval-mmdocrag-vlm-structure`, hybrid, top_k 10, `RAG_RERANKER=none`.
  The reranker is never run (known problem, #260 comment). RAG is on only for document questions.
- Order: `rag-retrieval agent-run` records the real agent turns (unchanged). Then
  `mmdocrag-generation sync|run|report`. `run` makes one Langfuse experiment per batch over the
  RECORDED turns (no agent call). It creates no evaluation rule and waits for no server judge.
- Item scores: deterministic ones (citations, tool decision, confusion, tokens, seconds) plus three
  Langfuse gallery templates (v4.77.0), run in-process by `JUDGE_INPROC_MODEL` (`deepseek-v4-pro`
  for phase B), LLM-judged, not human-checked:
  - `correctness_langfuse` (Check Correctness): `assistant_output` = the agent's answer,
    `expected_output` = the gold reference.
  - `groundedness_langfuse` (Check Answer Groundedness): `input` = the question, `output` = the
    answer, `context` = the tool results, one line per result (`(no tool results)` if none).
  - `relevance_langfuse` (Check Answer Relevance): `user_input` = the question, `assistant_output`
    = the answer.
- Template text: `gallery_templates.py`, copied verbatim from the Langfuse
  4.77.0 gallery (extracted from the web bundle, not retyped). The tests pin SHA-256 digests of the
  three texts. The gallery text has no output-format line, so `gallery_judges.py` appends one
  (the server adds its own). The mapping, label parsing and scores are in `gallery_judges.py`.
- Strict parsing: the reply must START with one of the template's labels (whole word,
  case-insensitive). Anything else is an error: no score, never a pass, and a reason line in the
  reasons log. Scores: correctness `true` 1 / `false` 0; groundedness `Grounded` 1, `Somewhat
  grounded` 0.5, `Not grounded` 0; relevance `Relevant` 1, `Somewhat relevant` 0.5, `Not relevant` 0.
  An item without a gold reference gets no correctness score.
- Groundedness also scores the XAI benchmark: `run --groundedness-judge` (`gallery_xai.py`), per
  turn, then the mean. It is skipped for `clarify` turns and when there is no evidence, and
  otherwise sees this turn's tool results, the earlier ones (prefill and earlier live turns) and,
  when no tool ran, the tool descriptions and model catalog. Multi-turn scenarios also get
  `groundedness_langfuse_turn_<n>`. Report signal only until a 40-verdict human spot-check reaches
  85% agreement. Correctness and relevance are not scored on XAI scenarios (2026-12-08).
- Not used in phase B: the server evaluators named `Check Answer Groundedness` and `Answer Relevance`
  (they hold older SIMXAI rubrics and are bound to `deepseek-v4.1-flash`). The earlier note that no
  Check Correctness template was available was wrong: the template is in the 4.77.0 gallery.
- Dropped from phase B: RAGAS `AnswerCorrectness` (`correctness_ragas_fallback`) and RAGAS
  `NoiseSensitivity`. Noise took about 83% of the judge time (one call per claim and passage). Gold
  precision and citation precision stay as the cheap retrieval-noise signals. RAGAS goal accuracy
  (`goal_accuracy_ragas`, `mmdocrag_ragas.py`, document RAG only; `ragas_judges.py` now holds just
  its shared helpers) runs only with
  `run --goal-accuracy` (off by default).
- `JUDGE_INPROC_MAX_TOKENS` defaults to 32000 in `judge_inprocess.py` (read at import). A
  `deepseek-v4-pro` reply that needs more fails with "output is incomplete due to max_tokens", costs
  about 32k tokens (roughly 170 to 200 s), and gives no score. Phase B runs set 64000 in the env.
- Subsets and resume: `run --per-type N --seed S` scores a stratified subset (seed default 260).
  `--batch-size` (default 1) makes one experiment and one append per batch. After a kill, re-run the
  SAME command (same `--out` and `--stamp`): finished question ids are skipped. No rule exists, so
  nothing is left enabled.
- Outputs (git-ignored): `results/rag_retrieval/mmdocrag-generation-items.jsonl` holds one row per
  question (scores, labels, usage, seconds) and the reasons log sits beside it. `report` writes the
  Markdown table (mean and 95% bootstrap interval, by type, tokens and seconds per turn).
  `report --compare-items` compares two judges on the questions both scored.
- Verdicts other than the labels, and failed calls, are never counted as a pass; a missing score
  leaves the item out of that metric's n.
- `correctness.py` (the SIMXAI scenario correctness judge) has a `CHECK_CORRECTNESS_TEMPLATE`
  labelled as the 4.77.0 text, but it uses single braces (`{assistant_output}`) and so differs from
  the extracted gallery text (`{{assistant_output}}`). Phase B does not use it; it is unchanged here.

- Running the retrieval eval locally (2026-12-08): start the stored-index container (`docker start
  rag-pg-255` holds the #255 scopes; `rag-pg-260` held MMDocRAG), put `RAG_DATABASE_URL`,
  `RAG_EMBED_MODEL`, `LLM_*` and `LANGFUSE_PUBLIC_KEY`/`SECRET_KEY`/`HOST` in a git-ignored file outside
  the repo and `source` it; never in the root `.env` (`RAG_ENABLED=true` there turns the plugin on for
  `start-system.ps1`). Do not `source` the root `.env` itself (it breaks the `CORS_ORIGINS` JSON). Pass
  `ingest` an absolute directory (the backend subprocess runs in `backend/`); `fetch-corpus` writes to
  `langfuse_eval/rag_retrieval/corpus-pdf/`. Use the `.venv` python (it has `psycopg`) with
  `PYTHONPATH=langfuse_eval/src`.
- `ingest --parser vlm` into a new scope re-parses every PDF (about an hour). To try another chunker on a
  stored VLM parse, copy it with `scripts/rag_clone_scope.py SRC DST CHUNKER` (`PYTHONPATH=backend`); the
  ablation results are in `rag_retrieval/contextual_results.md`.
