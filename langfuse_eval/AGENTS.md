# langfuse_eval — package conventions

The Langfuse-based evaluation pipeline lives here. It is a standalone Python
3.11+ package (its own `pyproject.toml`, installed editable into the repo
`.venv`); it never imports from `backend/`. It reads `evaluation/` read-only.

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
- `scenarios/` — the 100 new-schema case YAML files (92 converted + 8 new,
  numbers 093–100). Committed.
- `suites/` — the six per-suite manifests (`{schema_version, name,
  scenario_ids, source, required_difficulty_counts?}`). The aggregate
  manifests `nightly`/`release` are intentionally NOT converted: their
  scenario ids overlap other suites and Langfuse requires item ids to be
  unique across the whole project.
- `convert.py` — one-time conversion of the old scenarios (imports
  `simxai_eval.contracts` read-only). `inverse_case` rebuilds the old-schema
  dict losslessly; the round-trip test pins that.
- `push.py` — validates every case (schema, project-unique ids, prompt-leak
  rule, fixture paths, suite-manifest parity) **before any write**, then
  upserts one dataset per suite (`simxai/<suite>`) with complete items.
- `langfuse_client.py` — thin client factory reading `LANGFUSE_*` env vars.
- `parity.py` — builds golden grader verdicts from recorded runs under
  `evaluation/results` (via each run's v2 `run-index.json`); golden files live
  in `tests/golden/` keyed by scenario id, with per-run records keyed by
  `case_run_id` (repetition alone is ambiguous — up to 18 recorded runs share
  one `(scenario_id, repetition)` pair).

## Run commands

From the repo root:

```powershell
.venv\Scripts\simxai-langfuse-eval.exe convert
.venv\Scripts\simxai-langfuse-eval.exe push --dry-run
.venv\Scripts\simxai-langfuse-eval.exe push
.venv\Scripts\python.exe -m pytest langfuse_eval/tests -q
```

Tests that import `simxai_eval` (convert and parity) need
`PYTHONPATH=<repo>\evaluation/src` because the evaluation package is not
pip-installed (AGENTS.md rule). The default pytest temp root is broken on this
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
