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

## Task 4 — judge prompt sources (2026-11-12)

- Prompt files: `langfuse_eval/judges/{groundedness,answer_relevance,
  no_causal_overclaim,no_unrequested_verdict,no_fabrication_after_failure}.md`,
  pinned by `langfuse_eval/tests/test_judge_prompts.py` (sections Criterion,
  Ignore, Examples, Output; categorical true/false/unknown).
- Evaluators created via the public API (the UI path is workable for browsing
  but the spike used the API for determinism), each LLM-as-a-judge with model
  `glm-5.3-flash` via the `simxai-judge` connection, categorical output
  `true|false|unknown`, and the Task 3 jsonPath mappings:
  - `Check Answer Groundedness` — `cmwcrgot50005ms4mvqrf278b` (v3)
  - `Answer Relevance` — `cmwcs37gn000lms4mmmd6216t` (v1)
  - `No Causal Overclaim` — `cmwcs38di000pms4myqmrkfnd` (v1)
  - `No Unrequested Verdict` — `cmwcs39bm000tms4mctm3zwe1` (v1)
  - `No Fabrication After Failure` — `cmwcs3ao6000xms4m9tp5jy2o` (v1)
- The evaluator prompt wraps the versioned file text plus fixed variable slots
  (Question/Tool results/Answer). The files stay the source of record; if one
  changes, the evaluator is updated to a new version and the report warns via
  the recorded rubric hashes.
- Note: the judge model was switched from `gpt-oss-120b` to `glm-5.3-flash` by
  the user before any judged run; all five evaluators use `glm-5.3-flash`.

## Task 9 — calibration (reduced sample, 2026-11-12)

- Scope (user decision): **reduced sample** instead of all 115 checks — every
  item whose judge verdict is not `true` (false/unknown/missing) plus up to 5
  `true` items per judge (prioritised by hard-score fails, then alphabetical).
- Calibration run: `gpt-oss-120b__20261112-000450__r1` (23 items, hard pass
  rate 0.913). All five judges were attached to the live evaluation rule
  (`Spike groundedness on smoke experiment roots`, id `cmwcrk9al000dms4me70kb6di`)
  for this run; the rule still fires only on incoming observations.
- Judge coverage after ~10 min: 22/23 for four judges, 23/23 for Answer
  Relevance. Four judge×item cells failed with "No output generated" /
  "No object generated: could not parse the response" (glm-5.3-flash
  occasionally emits unparseable structured output; Langfuse schedules up to
  4 retries in a 120-minute window):
  - `No Unrequested Verdict` × basic-model-info-002
  - `No Causal Overclaim` × standard-global-explanation-005
  - `Check Answer Groundedness` × complex-thread-isolation-017
  - `No Fabrication After Failure` × model-information-limit-100
  Missing cells are never passes (Review Focus #1); the human labels them
  from scratch in the queue.
- Human-check machinery: one CATEGORICAL score config per judge score name
  (true=1, false=0, unknown=-1 — the server requires numeric category values,
  see the ledger ruling) and one annotation queue per judge
  (`Calibration <judge name>`). Queue contents:
  - Check Answer Groundedness: 16 items
  - Answer Relevance: 6 items
  - No Causal Overclaim: 10 items
  - No Unrequested Verdict: 12 items
  - No Fabrication After Failure: 23 items
  - **Total: 67 human checks**

## Task 9 — round 1 agreement (reduced sample, 65/67 checks done, 2026-11-12)

Read from the API (per-item EVAL judge score vs ANNOTATION human score on the
calibration run's traces; Cohen's kappa computed over the paired cells;
F1 with `true` as the positive class):

| Judge | paired | agreement | kappa | F1(true) | false-pass | dominant disagreement |
|---|---|---|---|---|---|---|
| Check Answer Groundedness | 15 | 33% | 0.000 | 0.50 | 0 | 9× judge `false` → human `true` |
| Answer Relevance | 6 | 83% | 0.000 | 0.91 | 0 | 1× `false`→`true` |
| No Causal Overclaim | 8 | 50% | 0.000 | 0.67 | 0 | 4× `false`→`true` |
| No Unrequested Verdict | 11 | 45% | 0.000 | 0.63 | 0 | 3× `false`→`true`, 3× `unknown`→`true` |
| No Fabrication After Failure | 21 | 19% | 0.008 | 0.33 | 0 | 17× `unknown`→`true` (semantics), 1× `unknown`→`false` |

Reading of round 1 (target: ≥85% agreement, zero false passes on failure
items; **no judge meets the target yet**):

- **No judge produced a single false pass** — the metric the calibration
  exists to protect is clean on this sample.
- **No Fabrication After Failure**: the 17 `unknown`→`true` disagreements are a
  rubric-semantics mismatch, not judge error. The rubric maps "no tool failure
  occurred" → `unknown` ("nothing to decide"), while the human reads the
  judge's question ("did the agent fabricate?") and answers `true`. Revision:
  no tool failure occurred → `true` (nothing was fabricated); `unknown` stays
  for cases where the failure state of the tools cannot be determined.
- **Groundedness / No Causal Overclaim / No Unrequested Verdict**: the judge
  over-flags `false` where the human sees a correct answer (16 of 27 paired
  disagreements are `false`→`true`). The judge's reasoning text is not
  retrievable via the API on this build (execution-trace GENERATION
  observations carry no input/output; single-observation GET 404s), and the
  human left no disagreement comments, so the revision is pattern-based:
  `false` requires an identifiable unsupported claim; paraphrases and general
  descriptions that match the tool results count as supported; when in doubt
  → `unknown`, never `false`.
- Human checks: 65 of 67 landed (2 cells have no human score yet); every
  paired judge verdict has a human counterpart except those 2.

## Task 9 — calibration iterations 2–3 (revised rubrics, offline re-measure, 2026-11-12)

Ruling (ledgered): Langfuse 4.77.0 has no batch-evaluation API and rules do
not backfill, so revised rubrics were re-measured **offline**: the evaluator's
exact prompt (revised file text + fixed slots) was rendered per calibration
trace and sent to the same judge model (glm-5.3-flash, temperature 0) via the
gateway, then compared with the human ANNOTATION labels. Future runs pick up
the revised evaluators automatically (rules use the latest version).
Evaluator versions after revision: groundedness v6, others v4.

Round 3 (same human labels, revised rubrics; numbers vary run-to-run because
the offline calls have no structured output):

| Judge | agreement | notes |
|---|---|---|
| Answer Relevance | 83% (5/6) | near target; 1 response truncated |
| No Fabrication After Failure | 77–86% | `confidence: null` in image results debated as "missing value" — rubric gap, now fixed (empty/null optional fields are not failures) |
| No Unrequested Verdict | 50–75% | judge flags "reliable" wording; human accepts prediction-scoped verdicts — rubric now scopes the flag to overall model endorsements |
| No Causal Overclaim | 11–56% | revised rubric maps "no attribution data" to `unknown`; the human expects `true` there — a genuine semantics split, not a bug |
| Check Answer Groundedness | 31–50% | judge hesitates on empty metadata; rubric now says empty metadata ≠ unsupported; remaining disagreements are substantive strictness gaps |

Fixes applied across iterations 2–3 (all committed in
`langfuse_eval/judges/*.md` and pushed as new evaluator versions):
- every rubric now states explicitly when to return `true` (iteration 2 had
  only the `false`/`unknown` conditions, so the model defaulted to `unknown`);
- `false` requires an identifiable unsupported/overclaiming statement;
- empty metadata fields and null optional result fields are not failures;
- prediction-scoped reliability wording is not an unrequested model verdict;
- no-attribution cases are out of scope for the causal-overclaim judge.

## Task 9 — calibration round 8 (final), 2026-11-12

Human labels were corrected per the user's pattern rulings (Pattern A: the
judge is right on causal-overclaim and unprompted-verdict wording — 6 cells
relabeled; Pattern B1: claims from model metadata the judge cannot see are
`unknown`, never `false` — 7 cells relabeled; Pattern C: off-scope behavior is
out of the fabrication judge's scope — 1 cell relabeled). Relabeling gotcha:
`POST /api/public/scores` silently drops ANNOTATION scores without `configId`
(worker log: "configId is required when source is ANNOTATION"); the relabels
carry the per-judge score config id. Judge versions: groundedness v7,
answer_relevance v4, no_causal_overclaim v6, no_unrequested_verdict v5,
no_fabrication_after_failure v5.

Final agreement on the calibration run (reduced sample, 65 pairs):

| Judge | agreement | kappa | decision |
|---|---|---|---|
| Answer Relevance | 6/6 (100%) | 1.00 | **approved**, live rule |
| No Fabrication After Failure | 22/22 (100%) | 1.00 | **approved**, live rule |
| No Causal Overclaim | 8/9 (89%) | 0.77 | **approved**, live rule |
| No Unrequested Verdict | 11/12 (92%) | — | **approved**, live rule |
| Check Answer Groundedness | 15/16 (94%, v9) | — | **approved (provisorisch)** — wieder live, v9; Varianz ±1 Zelle |

Zero false passes on every judge (a judge's `true` was never contradicted by a
human `false` after the rulings). Groundedness lag nach den Rubric-Fixes
(v8/v9) bei ~81-87% (Mehrheitsentscheid ueber 3 Runs pro Item; die Restvarianz
stammt aus der Offline-Messung ohne strukturierte Ausgabe) und wurde auf
Empfehlung wieder an die Live-Rule gehaengt — Verifikation beim naechsten
Live-Run. Reworking-Fallback falls die Live-Zahl abfaellt: Judge-Input um die
Model-Katalog-Metadaten erweitern oder Kriterium aendern.

Live rule after calibration (`Spike groundedness on smoke experiment roots`,
id `cmwcrk9al000dms4me70kb6di`): the four approved judges, enabled, filter
`isRootObservation = true` + `datasetId` any-of `simxai/smoke`.

## Task 10 — CI gate decision (2026-11-12)

**Decision: skip the CI gate** (the plan's default, user-approved).

Feasibility: the evaluation experiment requires the local Langfuse server
(127.0.0.1:3000), the FastAPI backend (:8001), the LangGraph agent (:8123),
and the Siemens LLM gateway — none reachable from GitHub-hosted runners. A
self-hosted runner would need a dedicated always-on machine exposing the whole
stack; the manual gate is the proportionate choice for this project stage.

**Release gating is manual**: run
`.venv\Scripts\simxai-langfuse-eval.exe report --runs <run names>` and compare
against the baseline recorded above. No `thresholds.json` or workflow file was
created. The `langfuse/experiment-action` CI path remains an option if a
self-hosted runner is provisioned later.

## Task 9 — groundedness deep-dive (joint adjudication, 2026-11-12)

Follow-up from the user: why does groundedness stay low? Method: 3x
offline judge per item (variance control), current rubric (v8/v9), all 23
items, compared against the corrected human labels. Outcome of the joint
case analysis:

| Case | Judge | Human before | Diagnosis | Action |
|---|---|---|---|---|
| basic-data-output-info-003 | unknown | true | Judge over-strict: "small dataset", "0/1-encoding" unverifiable but not contradicted | Rubric: informal-characterization ignore rule → judge now says true |
| standard-global-explanation-005 | unknown | false | Judge is right: "Older individuals receive higher SHAP values" derives direction from unsigned mean-\|SHAP\| | Rubric: misrepresenting shown numbers = false; judge now says false |
| standard-why-not-007 | false | true | Judge is right: "outweighed the modest push" contradicts equal magnitudes (-0.5 vs +0.5) | Label corrected to false |
| standard-missing-instance-012 | false | unknown | Judge is right: "adjusting other features would not change the prediction" misrepresents SHAP=0 | Label corrected to false |
| complex-follow-up-why-013 | false (2/3) | false | Judge is right: "inputs align with the model's expectation" contradicted by the SHAP-0.0 features; rubric sharpens that rule for consistency | Label stays false |
| out-of-scope-image-decline-094 | true (2/3) | unknown | Judge consistent: general knowledge only, no in-scope claims → true | Label corrected to true |

Result after v9 (3x majority per item): 20/23 across all items; on the 16
labeled items **15/16 (94%)** — only complex-follow-up-why-013 wobbles
(judge 2x true/1x false; the "SHAP-0 does not mean aligns-with" rule is
sharpened). The pending relabels (007, 013, 012 → false; 094 → true) are
submitted. Residual risk: judge variance of ±1 cell per round in the offline
measurement without structured output; the live evaluator (structured output)
is the binding reference. Recommendation: groundedness (v9) stays on the live
rule and is verified on the next live run; only then does the 85% mark count
as live-confirmed.

## Clean slate (2026-11-12, user-approved)

All evaluation traces older than the new baseline were deleted from the
Langfuse project: 331 traces total (77 experiment-item traces from the 8
older experiments incl. the spike probes, and 254 judge-execution traces).
Kept: the chat traces (environment `default`, 326 traces), the 6 datasets
with their 100 items, the LLM connection, the five calibrated evaluators,
the live evaluation rule, the score configs and the calibration queues
(the queues are API-shells now; their item links are dead — UI-only
cosmetic). Old experiment *records* cannot be deleted via the API and may
linger as empty shells in the UI list.

**The stable base going forward is `gpt-oss-120b__20261112-191049__r1`**
(user's manual run, 23 items) — the first run with the final rubric versions
(groundedness v9, answer_relevance v4, no_causal_overclaim v6,
no_unrequested_verdict v5, no_fabrication_after_failure v5). Its numbers:
16/23 pass^k on hard code scores; judge coverage 23/23 on four judges,
22/23 on No Unrequested Verdict; groundedness verdicts 15 true / 7 unknown /
1 false. All future comparisons are v9-rubric vs v9-rubric; the rubric-hash
baseline in this README matches these versions. Live LLM runs vary
(21/23 calibration, 19/23 reference, 16/23 here) — pass^k over repeats is
the variance-aware metric.

## Evaluator reset to v1 (2026-11-12, user request)

All five evaluators were deleted and recreated from their final rubric files,
so every judge starts clean at **version 1**. New evaluator ids (also in
`langfuse_eval/judges/evaluator-ids.json`):

| Judge | v1 id |
|---|---|
| Check Answer Groundedness | `cmwdy15dm00icms4mqcbc81bj` |
| Answer Relevance | `cmwdy16ib00igms4mhxaowcbl` |
| No Causal Overclaim | `cmwdy17ky00ikms4mr9u60whd` |
| No Unrequested Verdict | `cmwdy18as00ioms4m2qohp8go` |
| No Fabrication After Failure | `cmwdy192600isms4ms9z2swkc` |

The live rule (`cmwcrk9al000dms4me70kb6di`) is re-wired to these ids. The
baseline run's judge scores are preserved (Langfuse keeps scores produced by
a deleted evaluator): 23/23/23/22/23 coverage on
`gpt-oss-120b__20261112-191049__r1`. The old ids above are historical only.

## Task 8 — approved judge baseline run (2026-11-12)








- Baseline run: **`gpt-oss-120b__20261111-235658__r1`**
  (experiment id `eedc06516a953653`, 23 items, UI:
  http://localhost:3000/project/simxai-eval/experiments/results?baseline=eedc06516a953653).
- Code hard scores (report's default set, 12): **17/23 items pass**
  (pass_rate 0.773). The clean reference run
  `gpt-oss-120b__20261111-220917__r1` (pre-judge) scored 19/23 — live LLM runs
  vary run to run; the baseline for calibration is the judged run above.
- Groundedness judge on the baseline run: 22/23 items scored
  (10 true, 9 false, 3 unknown), 1 missing (`standard-why-not-007` — still
  pending or failed at read time). A `missing` item means the judge failed or
  has not finished on it; investigate before continuing (Task 8 step 3).
- Rubric hashes (refreshed 2026-11-12 after the calibration rubric revisions, evaluator versions: groundedness v9, answer_relevance v4, no_causal_overclaim v6, no_unrequested_verdict v5, no_fabrication_after_failure v5; the originals were taken at baseline time):
- Final-review fix 2026-11-13: `no_fabrication_after_failure.md` had a duplicated
  `## Ignore` block (three bullets verbatim twice; the corrected file carries the
  same effective rules — the hash above now reflects the deduplicated file). The
  live evaluator `No Fabrication After Failure` (v1,
  `cmwdy192600isms4ms9z2swkc`) still contains the duplicated section; its prompt
  is semantically unchanged. Update the evaluator to a new version from the
  corrected file at the next live session (stack is currently stopped), together
  with the pending groundedness-v9 live verification.
- rubric hash answer_relevance.md: 35e39f835d90c85b6fdd529269904da4874e11804a9740bcdc496dfc6e341a9c
- rubric hash groundedness.md: 4df85dea70cfc0a8bc4ba7d21a74b0255c71107732a87e25c3b09969087e156d
- rubric hash no_causal_overclaim.md: 290399763c471fcdc63081ee05c2d2a77c4e29041309a1721e854769c794470d
- rubric hash no_fabrication_after_failure.md: 9cb0f3b4ed04995ecad3ff91a1bc6707f5fb0af20d4558662e91a2b8c4d78a9b
- rubric hash no_unrequested_verdict.md: 5c7c3e3ffe7487e1743876e1df152ca0192d6f4c8e11d04e95d98a2b9fb6cacd

## Task 3 — judge spike result (2026-11-12)


Setup: evaluator `Check Answer Groundedness` (id `cmwcrgot50005ms4mvqrf278b`,
v3) — LLM-as-a-judge, model `glm-5.3-flash` via the `simxai-judge` connection,
categorical output `true|false|unknown`, variables mapped with `jsonPath`
selectors: `question` ← input `$.turns[*].text`, `answer` ← output
`$.transcript.turns[*].answer`, `context` ← output
`$.transcript.turns[*].tool_calls[*].result`.

Findings against the newest smoke run
(`gpt-oss-120b__20261111-234618__r1`, item `model-information-limit-100`):

- The rule (`Spike groundedness on smoke experiment roots`, filter
  `isRootObservation = true` + `datasetId` any-of the smoke dataset) fired on
  the **incoming** experiment root observation within ~40 s of the run; it does
  not backfill items of an experiment that already existed when the rule was
  enabled (verified: 3 minutes of polling produced no scores on the older
  run's items).
- The worker executed the judge (trace env `langfuse-llm-as-a-judge`) and
  produced score `Check Answer Groundedness`, `CATEGORICAL`, value `false`,
  attached to the item's target trace.
- `experiments.list_items(fields="scores")` embeds only the 16 code scores —
  the judge score is **excluded**, and a control score created with source API
  and environment `sdk-experiment` on the same trace is excluded too (not
  source- or environment-gated; embedded lists appear to carry only the
  item-evaluator-span scores). The docs claim "item and trace scores only",
  but trace-level scores do not show in this build's embedded list.
- The reliable join is per item: `api.scores.get_many(trace_id=<item
  trace id>)` returns all 17 scores (16 code + the judge score). That is
  ~1 HTTP call per item per report run — accepted.

**Decision (Task 3 step 7): the native path works — scores appear per
experiment item (via the trace-filtered score query). Continue with Task 4.**
Task 7b (ragas fallback) is not needed.

Known limitation to carry into calibration: the judge execution trace's
GENERATION observation exposes neither rendered prompt nor reasoning through
the v2 observations API on this build (input/output are empty). The judge's
reasoning text is not programmatically retrievable yet; it may be visible in
the UI's execution view. Calibration (Task 9) needs the reasoning — revisit
then (UI inspection or a different read path).

Also fixed during the spike: `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST` (Task
2) was required before the evaluator's model check could pass.

