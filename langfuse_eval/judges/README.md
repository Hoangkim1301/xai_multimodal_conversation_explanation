# Langfuse LLM judges — decisions and calibration record

This directory is the source of record for the Plan 4 judges: decisions taken
during the spike, the judge prompts, calibration numbers and the CI-gate
decision. Dates and numbers are recorded as they happened.

## Task 2 — judge LLM connection (2026-11-12)

- The UI save path failed with `Invalid base URL: Blocked IP address detected`
  (the user saw "Blocked IP address detected"): the gateway hostname
  `api.siemens.com` resolves to `100.64.1.1` (the corporate ZSATunnel CGNAT
  range), which Langfuse's SSRF deny-list blocks by design.
- Fix (self-hosted escape hatch from the Langfuse docs):
  `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST=api.siemens.com` in
  `langfuse/.env` (the compose wires it into both web and worker; the hostname
  is not a secret). Stack recreated.
- Connection created via `npx @langfuse/cli api llm-connections upsert`
  (user-approved CLI route after the UI save was blocked): provider name
  **`simxai-judge`**, adapter `openai`, base URL `https://api.siemens.com/llm/v1`,
  custom model `gpt-oss-120b`, default models off. The API key came from the
  repo `.env` and was piped to the CLI via stdin (never on a command line, in
  output or in git).
- Worker reachability verified from inside the container: an authenticated
  `GET /v1/models` returns 200 (the same request without the key returns the
  gateway's 403 — not a network problem). The full worker round-trip is
  exercised by the Task 3 test evaluation.

## Task 1 — judge score join keys (2026-11-11/12)

Probed against the live Langfuse server 4.77.0 (project `simxai-eval`), read
only:

- `GET /api/public/v3/scores` (and the SDK's `api.scores.get_many`) returns
  score rows **without** `observationId`, `traceId` or `datasetRunId` fields on
  this build. The row fields are: `id`, `name`, `value`, `dataType`,
  `source`, `timestamp`, `environment`, `createdAt`, `updatedAt`, `projectId`,
  `comment`, `configId`, `metadata`, `authorUserId`, `queueId`, `subject`.
  (`fields=all` is rejected with 400; the v2 single-score endpoint 404s.)
- The experiments API **is** the join: `api.experiments.list_items(...,
  fields="scores,io")` returns one row per experiment item with
  - `experimentItemId` — equal to the Langfuse dataset item id, which equals
    the scenario id (`<slug>-<NNN>`); this is the join key.
  - `experimentId` / `experimentName` — which run
    (`{llm}__{YYYYMMDD-HHMMSS}__r{i}`), so per-model grouping needs no extra
    lookup.
  - `traceId` — the trace of the item's root observation
    (`experiment-item-run`, `isRootObservation = true`), whose output is the
    full task payload (transcript, failure, model aliases).
  - `scores` — item and trace scores attached to that item, each with
    `subject: {kind: "observation"|"trace", id, traceId}`. Code-evaluator
    scores arrive with `kind: "observation"` pointing at the item's `evaluate`
    span. Judge scores on the root observation arrive with the root's ids.
  - `input` / `output` / `expectedOutput` with `fields="scores,io"`.
- Experiment-level scores (e.g. `pass_rate`) are returned by
  `api.experiments.list()`, not by `list_items`.

**Decision:** the report joins through experiment items —
`experiment_item_id` (== scenario id) + `experiment_name` (== run name) +
the item's embedded `scores` list. No score-row-field join is needed because
the v3 score list on 4.77.0 carries no trace/observation columns; per-item
score queries would be 23 × judges HTTP calls per run and are not used.
Fallback if `list_items` ever loses the embedded scores: the root observation
`experiment-item-run` is per-item, but its metadata carries only run-level
keys (no `datasetItemId`), so the fallback would be question text + position —
not needed today.

- Experiment names confirmed via `npx -y @langfuse/cli api experiments list
  --from-start-time <ISO>` (requires `--from-start-time`) and the SDK.
