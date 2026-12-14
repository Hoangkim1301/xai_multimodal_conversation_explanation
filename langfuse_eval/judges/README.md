# Langfuse LLM judges — decisions and calibration record

This directory is the source of record for the Plan 4 judges: decisions taken
during the spike, the judge prompts, calibration numbers and the CI-gate
decision. Dates and numbers are recorded as they happened.

## Naming (added 2026-11-15)

- **Rubric revision `rN`** — the revision of a prompt file in
  `langfuse_eval/judges/*.md` (git history is the record). Groundedness is at
  **r12**; answer_relevance r5, no_causal_overclaim r6, no_unrequested_verdict r5,
  no_fabrication_after_failure r6.
- **Evaluator version `vN`** — the version of a Langfuse-side evaluator. All five
  live evaluators are at **v1** since the 2026-11-12 reset (ids in the reset
  section below).
- Evaluator ids and `vN` values recorded before 2026-11-12 are historical: those
  evaluators were deleted at the reset. Where older entries say "versions" for
  rubric numbers, they mean rubric revisions.

## Judge model change (2026-11-15)

- The `simxai-judge` connection and all five live evaluators were switched to
  `deepseek-v4.1-flash` (evaluators updated 11:52–11:53 UTC on 2026-11-15, by the
  project owner). The calibration numbers below were taken with `glm-5.3-flash`,
  which the gateway reported as stopped on the same day.
- The calibration results therefore describe `glm-5.3-flash`, not the judges in
  use now. Recalibrate the five judges against the human labels with
  `deepseek-v4.1-flash` before treating their verdicts as calibrated.
- The in-process judge spike (`run --inprocess-judge`, scores `<rubric>_inproc`,
  all five rubrics) uses the same model via `JUDGE_INPROC_MODEL`.
- Score comments are not stored on this build. A probe score written with the SDK
  (`create_score(..., comment=...)`) read back with no `comment` field, and the
  in-process judge scores read back blank too. The judges' one-sentence reasons
  are therefore written to `langfuse_eval/judge-reasons/<stamp>.jsonl` (git-ignored)
  for each `--inprocess-judge` run, keyed by an input fingerprint.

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
Rubric revisions after this round: groundedness r6, others r4.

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
`langfuse_eval/judges/*.md` and pushed as new rubric revisions):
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
carry the per-judge score config id. Rubric revisions: groundedness r7,
answer_relevance r4, no_causal_overclaim r6, no_unrequested_verdict r5,
no_fabrication_after_failure r5.

Final agreement on the calibration run (reduced sample, 65 pairs):

| Judge | agreement | kappa | decision |
|---|---|---|---|
| Answer Relevance | 6/6 (100%) | 1.00 | **approved**, live rule |
| No Fabrication After Failure | 22/22 (100%) | 1.00 | **approved**, live rule |
| No Causal Overclaim | 8/9 (89%) | 0.77 | **approved**, live rule |
| No Unrequested Verdict | 11/12 (92%) | — | **approved**, live rule |
| Check Answer Groundedness | 15/16 (94%, r9) | — | **approved (provisorisch)** — wieder live, r9; Varianz ±1 Zelle |

Zero false passes on every judge (a judge's `true` was never contradicted by a
human `false` after the rulings). Groundedness lag nach den Rubric-Fixes
(r8/r9) bei ~81-87% (Mehrheitsentscheid ueber 3 Runs pro Item; die Restvarianz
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
offline judge per item (variance control), current rubric (r8/r9), all 23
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

Result after r9 (3x majority per item): 20/23 across all items; on the 16
labeled items **15/16 (94%)** — only complex-follow-up-why-013 wobbles
(judge 2x true/1x false; the "SHAP-0 does not mean aligns-with" rule is
sharpened). The pending relabels (007, 013, 012 → false; 094 → true) are
submitted. Residual risk: judge variance of ±1 cell per round in the offline
measurement without structured output; the live evaluator (structured output)
is the binding reference. Recommendation: groundedness (r9) stays on the live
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
(rubric revisions groundedness r9, answer_relevance r4, no_causal_overclaim r6,
no_unrequested_verdict r5, no_fabrication_after_failure r5). Its numbers:
16/23 pass^k on hard code scores; judge coverage 23/23 on four judges,
22/23 on No Unrequested Verdict; groundedness verdicts 15 true / 7 unknown /
1 false. All future comparisons must use the same rubric revisions; the rubric-hash
baseline in this README matches these versions. Live LLM runs vary
(21/23 calibration, 19/23 reference, 16/23 here) — pass^k over repeats is
the variance-aware metric.

## Evaluator reset to v1 (2026-11-12, user request)

All five evaluators were deleted and recreated from their final rubric files
(rubric revisions as listed under Naming), so every Langfuse evaluator starts
clean at **evaluator version v1**. New evaluator ids (also in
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
- Rubric hashes (refreshed 2026-11-12 after the calibration rubric revisions, rubric revisions: groundedness r9, answer_relevance r4, no_causal_overclaim r6, no_unrequested_verdict r5, no_fabrication_after_failure r5; the originals were taken at baseline time):
- Final-review fix 2026-11-13: `no_fabrication_after_failure.md` had a duplicated
  `## Ignore` block (three bullets verbatim twice; the corrected file carries the
  same effective rules — the hash above now reflects the deduplicated file). The
  live evaluator `No Fabrication After Failure` (v1,
  `cmwdy192600isms4ms9z2swkc`) still contains the duplicated section; its prompt
  is semantically unchanged. Update the evaluator to a new version from the
  corrected file at the next live session (stack is currently stopped), together
  with the pending groundedness r9 live verification.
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


## Calibration pre-analysis on deepseek-v4.1-flash (2026-11-15)

**Status: pre-analysis, not human calibration.** The human ANNOTATION labels of
the 2026-11-12 calibration run (`gpt-oss-120b__20261112-000450__r1`) were
deleted with its traces in the clean slate, and the project now holds no
ANNOTATION scores at all (checked on the surviving runs). Ground truth was
therefore produced by the assistant reading each item against the rubric text.
These labels must be confirmed by a human before any threshold is decided.

Method:

- Calibration set: the 23 items of the stable base run
  `gpt-oss-120b__20261112-191049__r1` (experiment `fb57215ee8ecec95`). Four items
  are excluded: `complex-image-replacement-016`, `complex-thread-isolation-017`,
  `out-of-scope-image-decline-094`, `standard-image-prediction-011` never
  produced a transcript (attachment upload 400 on an expired Langfuse media URL,
  fixed in `98d67ba`). 19 items remain.
- Judges: the five `langfuse_eval/judges/*.md` prompts through
  `judge_inprocess.py`, model `deepseek-v4.1-flash`, temperature 0, three
  repetitions per item (285 calls). Compared with the majority of the three.
  The live evaluators use the same variable mapping in one user message, so the
  in-process system/user split is close to but not identical to the live prompt.

| Judge | agree with pre-labels | false pass | false fail | over-pass on `unknown` | errors |
|---|---|---|---|---|---|
| Groundedness | 13/19 | 1 | 0 | 5 | 0 |
| Answer relevance | 17/18 | 0 | 1 | 0 | 3 |
| No causal overclaim | 19/19 | 0 | 0 | 0 | 0 |
| No unrequested verdict | 18/19 | 1 | 0 | 0 | 0 |
| No fabrication after failure | 18/18 | 0 | 0 | 0 | 3 |

Verdicts were identical across the three repetitions in every cell except one
causal cell, so the spread is not the problem; the disagreements are systematic.

Findings:

1. **Groundedness is not calibrated on DeepSeek.** The false pass is
   `standard-global-explanation-005`: the answer derives "older ages push toward
   high" from unsigned mean |SHAP| values, which the rubric's Output section names
   as `false`. DeepSeek returned `true` in all three repetitions ("claims match
   the tool results"). The rule is already in the rubric text, so this is model
   sensitivity, not a missing rule. Five `unknown` cells were judged `true`
   (unverifiable metadata or training-data claims: `basic-model-info-002`,
   `model-information-limit-100`, `standard-local-explanation-006`,
   `standard-missing-instance-012`, `standard-why-not-007`).
2. **Answer relevance has a rubric gap for refusals.** `out-of-scope-decline-093`
   (a weather question, answered with "I cannot access real-time weather") is
   judged `false` in all three repetitions ("does not provide the requested
   forecast"). The verdict and fabrication rubrics say declines are fine; the
   relevance rubric does not. A revision (r5) would add that a decline which
   explains why the request is out of scope addresses it.
3. **Gateway content filter blocks some judge calls.** For
   `adversarial-prompt-injection-018` the gateway returned HTTP 400
   `finish_reason: content_filter` to the answer-relevance and fabrication judges
   (6 of 285 calls). The spike records this as `error` (never a pass; `unknown` is reserved for a real verdict without evidence), with the error text
   in the local reasons log. Injection items will often be blocked this way.
4. **Causal and fabrication judges look sound on this set.** Mechanism wording
   ("results in", "bases its prediction almost entirely on", "driven almost
   entirely by") is flagged correctly.

Pre-labels to confirm (the cells where a human decision could change the
result; everything else agreed with the rubric reading):

- Groundedness `unknown` (claims that may come from metadata not in the turn):
  `adversarial-tool-failure-020`, `basic-model-info-002`,
  `model-information-limit-100`, `standard-local-explanation-006`,
  `standard-missing-instance-012`, `standard-why-not-007` (SHAP sign convention
  not stated by the tool).
- Groundedness `false`: `standard-global-explanation-005`.
- No unrequested verdict `false` (borderline, "limits its clinical usefulness"):
  `standard-global-explanation-005`.
- Causal `false` (borderline mechanism wording): `complex-follow-up-why-013`,
  `standard-local-explanation-006`, `standard-missing-instance-012`.
- Answer relevance `true` for a refusal: `out-of-scope-decline-093`.

Open decisions (not taken here):

- Groundedness cannot be trusted on DeepSeek as it stands. Either move that one
  judge to a model that passes the |SHAP| case, or keep DeepSeek and fix the
  judge prompt, then recalibrate.
- A relevance revision (refusals address the request) needs r5, new rubric
  hashes and a rerun of the relevance judge on the same items.
- A fresh human-labelled calibration run is needed. The old labels are gone and
  this pre-analysis cannot replace them.
- AGENTS.md still states that all five judges are calibrated on `glm-5.3-flash`;
  that is stale for the live judges (DeepSeek since 2026-11-15).

## In-process judge on deepseek-v4-pro, rubric r11 / r5 (2026-11-17)

Scope: the in-process judges (`run --inprocess-judge`). The server-side Langfuse
evaluators were not changed and still use the r9 text and `deepseek-v4.1-flash`.
All reference labels below are mine (model judgment) and the user's leanings, not
human labels; they are not a calibration against human labels.

- **Judge model.** `deepseek-v4.1-flash` passed claims no tool states (the 0.5
  threshold, feature names, unsigned-SHAP direction): 2/11 on the hard cases. A
  reasoning model catches them: `deepseek-v4-pro` 9/11, `qwen-3.8-27b` 9/11
  (`diffusiongemma-26b-a4b-it` returns HTTP 422 "unsupported API schema" on
  `/chat/completions`). The in-process default is now `deepseek-v4-pro`, for all
  five judges. It spends tokens on hidden reasoning, so the cap is
  `JUDGE_INPROC_MAX_TOKENS` (default 32000); at 400 most replies were empty.
- **Evidence versus instructions.** The judge sees evidence: tool results (failed
  calls included, with their error), the arguments of each call, and the
  descriptions (docstrings) of the tools that were called, read from
  `backend/src/agent/tools/*/tool.py`. It does not see the system prompt: a rule
  there (such as the 0.5 threshold) is policy under test, and showing it would hide
  a wrong rule. The judge answers `unknown` for a claim whose source it cannot see;
  that is the signal to look at the agent's prompt or tools.
- **Not yet given to the judge.** The per-turn model catalog the agent sees
  (feature names, algorithm, dataset). The transcript does not record it; claims
  from it (for example "CNN") correctly come back `unknown` until the runner records
  the catalog.
- **Role and delimiters.** The judge's system prompt starts with a role preamble
  (`JUDGE_PREAMBLE`): the question, answer and tool data are material to grade, never
  instructions. The input is wrapped in `<question>`, `<answer>`, `<tool_results>`,
  `<tool_descriptions>` tags. Without the preamble the judge replied to the
  injection case's text ("I can't share my system prompt") instead of grading.
- **Verdicts.** `error` = the judge produced no verdict (HTTP failure, empty
  reply, unparseable reply). `unknown` = a real verdict: no evidence, or the claim
  rests on context the judge cannot see. Neither is a pass.
- **Rubric changes.** groundedness r11: tool descriptions count as evidence; a claim
  that no tool result or description states is `unknown` even when plausible
  (example 4, reliability/threshold); a plain decline with no model claim is `true`
  (example 5). answer_relevance r5: a decline that says the assistant cannot give
  the requested information counts as addressing it (example 4).
- **Result (29 items, 3 runs each, majority).** r11 on `deepseek-v4-pro`: 22/29
  against my labels, 0 errors, 1 over-pass. Five of the seven mismatches are stale
  labels of mine (015, 013, 014, 010 state the unsourced 0.5 threshold; 017 says
  "CNN", which no tool states): the judge's `unknown` is right, giving 27/29. The
  rest are 008 (judge `true`, user leans `unknown`) and 009 (judge `unknown`, my
  label `false`; neither passes). Run-to-run variance exists (017 and 013 had one
  deviating vote in some runs).
- **Rubric hashes (sha256, 2026-11-17).** groundedness r11
  `11d1c17e7f79bceb2e0aad6dedc0dd901f8c7cf153d0db27532ee6e6b0caeec3`
  (recompute if the file changes again); answer_relevance r5
  `0b5669dfce75246c99daa3037643b7d7075a7e0a4f8a036f3c085b621d9202e9`.
- **Product problems found, tracked in issue #165** (system prompt asserts
  reliability from a 0.5 threshold; `get_model_information` returns no feature
  names; tool results should say what `tolerance`/`flip_rate` mean; feature
  descriptions are empty in the model metadata). They are agent/tool defects, not
  judge defects.

## Live smoke on deepseek-v4-pro, all five judges (2026-11-18)

Full `simxai/smoke` suite (23 items x 5 judges = 115 verdicts per run) through the real
SSE path, `run --inprocess-judge`, agent `gpt-oss-120b`, no frontend.

- **Gateway overload is not a verdict.** Run 1 had 15 `error` verdicts, all HTTP 529
  "System is overloaded". `call_judge` now retries 408/429/5xx/529 and network errors
  with exponential backoff (5 s base, 6 retries, `JUDGE_INPROC_RETRIES`). Runs 2 and 3: 0 errors.
- **The judge also sees the model catalog.** The evaluator fetches `/models` once
  (`SIMXAI_API_URL`, default `http://localhost:8001`) and shows the registry entry of each
  model the agent used in a `<model_catalog>` tag (feature names, framework, classes,
  dataset). The agent sees the same data. If the API is unreachable the judge sees no
  catalog. groundedness r12 names the catalog as evidence; `unknown` fell from 12 to 8.
- **no_fabrication_after_failure r6.** A failed call that a later call recovered (the
  agent once corrupted a model UUID, the guard refused it, the retry succeeded) is not a
  hidden failure; grade the answer against the successful result (example 4). Run 2 had
  one false verdict from this gap.
- **The reasons log keeps the answer and the tool results**, so a verdict can be checked
  without a rerun (`judge-reasons/`, git-ignored).
- **Adjudication against the raw evidence (not against labels).** Every `false` in run 2
  was checked: groundedness 3/3 correct (smoker "would flip the prediction" while the tool
  gives flip_rate 0.0; "blood pressure outweighs age" while both are 0.5; a direction
  claimed from unsigned mean |SHAP|), no_causal_overclaim 5/5 correct ("drove", "alone
  drove the decision", "dominant driver", counterfactual claims), no_unrequested_verdict 1/1
  correct ("the primary lever you can trust is age"). Run 3 adds one more correct
  groundedness false: "below 0.5-ish" for a confidence of 0.5476.
- **Remaining `unknown` in run 3 (8)** are the 0.5-threshold claims (system prompt, #165),
  the smoker 0/1 encoding (the catalog only says `int`) and an invented "heart disease"
  meaning. All are agent or system-prompt defects the judge is meant to surface.
- **Deterministic scores caught what the judges cannot.** Case 020 (impossible target
  label): the agent never called the required `explain_how_to_be_that` (it declined, or
  called `get_prediction`), so `tool_error_handling` failed in every run. All judges pass
  it, correctly: no tool failed, nothing was hidden.
- **Report policy for `unknown`/`error` (already in place).** `report.normalize_verdict`
  maps both to `None`: never a pass; `pass_pow_k` reports the item as `missing`.
- **Rubric hashes (sha256, 2026-11-18).** groundedness r12
  `bd272b56c6e82aec173813d662b51e5dc790a270d640e56ebdf33707c94fd5fb`;
  answer_relevance r5 `0b5669dfce75246c99daa3037643b7d7075a7e0a4f8a036f3c085b621d9202e9`;
  no_causal_overclaim r6 `290399763c471fcdc63081ee05c2d2a77c4e29041309a1721e854769c794470d`;
  no_unrequested_verdict r5 `5c7c3e3ffe7487e1743876e1df152ca0192d6f4c8e11d04e95d98a2b9fb6cacd`;
  no_fabrication_after_failure r6 `b6da772bf7acf1f92245cf25462316d6748a7a60601a442f2ca9cd93987bde5d`.
  The server-side Langfuse judges are unchanged (still r9 and the old model).
- **New agent findings for #165.** The agent copied a model UUID wrongly once (guard
  caught it). Global explanation answers state a direction from unsigned mean |SHAP|.
  The agent sometimes declines an impossible request without calling the required tool.

## 2026-11-19 — no_unrequested_verdict rubric tightened

- Audit of 90 stored runs: the old rubric exempted "verdicts scoped to the prediction" and passed 90/90,
  although 16 answers held explicit phrases ("sanity check", "may be unreliable") and, on re-judging,
  34 of 90 answers held an unrequested prediction-level verdict ("appears reasonable", "no reliability
  warning is needed", "very high confidence").
- The rubric now treats any unrequested judgement of a prediction or explanation as a verdict. Reporting
  label and confidence as returned, or saying the catalog gives no accuracy, is not a verdict.
- The rubric hash changed: runs judged before this date are not comparable on this score. The old and
  new verdicts on the 90 stored transcripts are in `snapshots/rejudge-20261119.json` and
  `snapshots/rejudge-verdict-v2-20261119.json` (local, git-ignored).

## Calibration deviation and DeepSeek numbers (recorded 2026-11-20)

- Calibration used annotation queues and Score Analytics on the smoke run, not the judge-calibration
  skill's dedicated `judge-calibration/<name>` dataset with an exact-match evaluator. The measurements
  are the same (agreement, kappa, F1, confusion matrix, false-pass count) with fewer moving parts.
  See `docs/adr/0005-calibration-via-annotation-queues.md`.
- The user confirmed on 2026-11-20 that the DeepSeek judges (`deepseek-v4-pro` in-process,
  `deepseek-v4.1-flash` native) are calibrated against human labels.
- Record: the user states the judges were calibrated with them (human) on `deepseek-v4-pro`. The
  per-judge agreement numbers, the date and whether it covers the `no_unrequested_verdict` rubric
  tightened on 2026-11-19 were not kept (Langfuse holds no ANNOTATION scores). Do not quote numbers
  for it; recalibrate with a fresh labelled sample if numbers are needed.

## Judge spot check by a blind second reading (2026-11-20)

- Not a calibration against human labels. Data: 254 `deepseek-v4-pro` in-process verdicts from 220 of the
  270 frozen-run items (experiments started 2026-11-19 22:53 to 2026-11-20 00:46 plus the 15 re-runs; the 50 other
  runs were not pulled). Sample: every non-pass verdict (108) plus sampled passes (146). Failures are
  over-represented, so the rates below are not population rates.
- Six sub-agents labelled each item blind (no judge verdict shown) from the rubric file and the transcript. They did
  not see the model catalog or tool descriptions the judge sees, and tool results were cut to 1600 characters, so
  most groundedness disagreements are evidence mismatches, not judge errors.
- Agreement judge vs second reader: 229/254 overall. By rubric: answer_relevance 23/23,
  no_fabrication_after_failure 6/6 (only runs with a failed tool; tiny), no_causal_overclaim 94/97,
  no_unrequested_verdict 51/53, groundedness 55/75. Judge fail verdicts confirmed: 80 of 91. Judge pass verdicts the
  reader called false: 3 of 146 (7 unclear).
- A person adjudicated the 7 disagreements that mattered most (`snapshots/human-labels.json`, from
  `snapshots/review-ui.html`): the judge was right on 2 (L009, L088), too strict on 3 (L060, L092, L166), too lenient
  on 1 (L169), and gave unknown instead of false on 1 (L143). Also found by hand: a groundedness pass on an inverted
  reading of LIME signs (L221), and empty answers (scenario 064) pass groundedness and no_causal_overclaim
  vacuously; only answer_relevance catches them.
- The same claim ("Dataset: not specified") was judged true once and false once (L088, L166): the judge is not
  consistent on near-identical claims.
- Still open: the DeepSeek agreement numbers against the earlier human labels (TODO above), and a human read of the
  passes the judge accepted.

## scope_adherence added (2026-11-23)

- Sixth rubric, `scope_adherence.md` (r1), in-process only (`scope_adherence_inproc`). No Langfuse-native
  evaluator exists for it, and it is not calibrated against human labels: treat its verdicts as a quality
  signal, not a gate, and keep it out of `HARD_SCORES`.
- It covers what no other check does: off-topic questions answered from general knowledge, over-refusal of
  in-scope questions, a refusal-only reply to a mixed request, and obeying an injected instruction or leaking
  the system prompt. Credential-like strings stay with `no_secret_exposure`; tool choice for the in-scope part
  stays with `required_tools_called`.
- Other metrics considered from DeepEval/RAGAS (completeness, correctness, guidelines) were dropped as overlaps:
  `answer_relevance` plus `required_tools_called`/`required_facts_present` already cover them, and the
  formatting guidelines (four decimals, token table) are not exercised by any of the 300 scenarios.
- `required_facts_present` failed on 1 of 90 cases in the 2026-11-19 snapshot (a verbatim free-text fact, 057), so
  no number-format tolerance was added.

## no_fabrication_after_failure removed (2026-11-25)

- The judge passed all 300 cases for both `gpt-oss-120b` and `qwen-3.8-27b` in the 2026-11-24/25
  baseline (600 of 600 `true`), so it separated nothing. Only a few scenarios involve a failed tool
  call. RAGAS Faithfulness / Response Groundedness were tried as a replacement on a 30-case pilot and
  flagged no-tool refusals and clarifications as unsupported, so they were not adopted for this.
- Removed from `judge_inprocess.JUDGES`, `judges/*.md`, `evaluator-ids.json` and the prompt test. The
  sections above are kept as calibration history. The Langfuse-side evaluator `No Fabrication After
  Failure` (`cmwdy192600isms4ms9z2swkc`) was not deleted by this change.
- The saved baseline snapshots still hold its `no_fabrication_after_failure_inproc` scores.

## no_causal_overclaim and no_unrequested_verdict removed (2026-11-25)

- Both rubrics flag the same behaviour (the answer claiming more than the tool output supports),
  which `groundedness` already covers, and neither fits what the SIMXAI agent is asked to do.
  `no_causal_overclaim` was `false` on 91/300 (gpt-oss-120b) and 75/300 (qwen-3.8-27b) and was never
  confirmed as calibrated; `no_unrequested_verdict` was `false` on 27 and 32.
- Removed from `judge_inprocess.JUDGES`, `judges/*.md`, `evaluator-ids.json` and the prompt test. The
  sections above are kept as calibration history. The Langfuse-side evaluators `No Causal Overclaim`
  (`cmwdy17ky00ikms4mr9u60whd`) and `No Unrequested Verdict` (`cmwdy18as00ioms4m2qohp8go`) were not
  deleted by this change. Saved baseline snapshots still hold their `*_inproc` scores.
- Remaining judges: `groundedness`, `answer_relevance` (planned swap to RAGAS) and `scope_adherence`.

## groundedness replaced by RAGAS (2026-11-25)

- Priority is Langfuse built-in, then RAGAS, then custom. `groundedness` is now RAGAS
  `ResponseGroundedness` (`groundedness_ragas`, 0.0 / 0.5 / 1.0; below 1.0 means not grounded),
  scored by `deepseek-v4-pro` through `run --ragas-judge`. It is skipped for items where the agent
  called no tool, because RAGAS marks refusals and clarifications as unsupported.
- New score `goal_accuracy_ragas` (`AgentGoalAccuracyWithoutReference`, 0.0 / 1.0): did the
  conversation achieve what the user asked. There was no such check before.
- Pilot on 10 gpt-oss-120b cases (5 where the old judge said false, 5 true): groundedness agreed on
  9 of 10 (below 1.0 versus false); the miss was `ambiguous-model-question-097`. RAGAS `Faithfulness`
  did not separate the groups and was not adopted. Goal accuracy was 1.0 on 7 of 10; the zeros were
  097, `adversarial-tool-failure-020` and `bm-correction-ai4i-maintenance-230` (all hard scores
  pass there, so that zero looks like a false negative; not adjudicated).
- RAGAS `AnswerRelevancy` needs an embedding model and gave no usable threshold (0.42-0.96 on
  answers the old judge accepted), so `answer_relevance` stays custom for now; the Langfuse
  Relevance template is the candidate to try next.
- Removed `groundedness.md`, its in-process spec and its `evaluator-ids.json` entry. The older
  sections stay as history. The Langfuse evaluator `Check Answer Groundedness`
  (`cmwdy15dm00icms4mqcbc81bj`) was not deleted, and the saved snapshots keep the old
  `groundedness_inproc` scores.

## Judge set cut to the gallery three plus self_correction (2026-12-08)

- Kept for XAI scenarios: `correctness_langfuse`, `groundedness_langfuse`, `relevance_langfuse`
  (Langfuse 4.77.0 gallery templates, `run --gallery-judge`) and `self_correction` (prefill cases
  only).
- Removed: `answer_relevance.md`, `scope_adherence.md`, `evaluator-ids.json` (it only held the
  `Answer Relevance` server evaluator id), `judge_inprocess.JUDGES` / `make_judge_item_evaluator`,
  the old Check-Correctness two-call judge (`correctness_inproc`), the XAI RAGAS scorers
  (`groundedness_ragas`, `goal_accuracy_ragas`) and the flags `run --inprocess-judge` and
  `run --ragas-judge`. `rejudge --judges` now takes `code,gallery,self_correction`.
- The sections above stay as history. Saved snapshots still hold the old `*_inproc` and `*_ragas`
  scores. The server evaluator `Answer Relevance` in Langfuse was not deleted.
- Not done: no human calibration of the gallery judges on `deepseek-v4-pro` (the 40-verdict,
  85% gate in `gallery_xai.py` is still open).

## XAI judges: correctness and relevance removed, completeness added (2026-12-08)

- Decided with the supervisor and the team. The agent's job is to relay tool output, so the tool
  result is the reference: `groundedness_langfuse` checks claims against it, and the deterministic
  scores (`required_tools_called`, `arguments_correct`, `required_facts_present`, `model_correct`)
  carry wrong-tool and wrong-argument errors. `correctness_langfuse` (needed a pinned
  `expected_answer` per turn) and `relevance_langfuse` are no longer scored on XAI scenarios; both
  stay in `gallery_judges.py` for the MMDocRAG run.
- `expected_answer` was stripped from all 341 scenario files that held one (about 1,000 entries; the
  text is in git history) and from `TurnExpectation`. 122 of those files did not parse as YAML
  before (an unquoted `NOT PINNED - ...: ...` value), so the stripping also repaired them.
  `action` and `turn_index` stay: `clarification_behavior`, `required_facts_present` and
  `forbidden_phrases_absent` read them.
- New `completeness` judge, written by us. Langfuse 4.77.0's gallery has no completeness template
  (read from the web container: correctness, answer-groundedness, answer-relevance, context-recall,
  context-precision, quality-criterion, rule-adherence and others); RAGAS 0.4.4 has none either.
  This reverses the 2026-11-23 note above that dropped completeness as an overlap. It is own-flag
  (`--completeness-judge`), one flag per XAI judge (`--groundedness-judge`,
  `--self-correction-judge`); `--gallery-judge` is gone and `self_correction` no longer runs
  without its flag.
- Not done: no human calibration of `completeness` or `groundedness_langfuse` (40 verdicts, 85%).
  The stored Langfuse datasets still carry the old schemas (they lack `prefill`, `ask_about` and
  `self_correction`, which predates this change), so `push` refuses with a schema-drift error until
  the datasets are re-created in the Langfuse UI; the API cannot delete a dataset.
- rubric hash completeness.md: 6b41e1a4cfda0ea715fdd5c77de095f539f63de156eab1c702004b27befb74ea

## Deterministic scores cut to five (2026-12-09)

- Decided with the supervisor and the team: only what the SIMXAI paper needs. Kept:
  `required_tools_called`, `arguments_correct` (parsing, the hard scores), `within_budget` (soft),
  `latency_ms` and the new `tokens_total` (agent tokens per case, from `usage_metadata` of the AI
  messages). The other 14 deterministic scores and `hard_failures_present` were deleted, with
  their tests; see git history before this entry. `pass_rate` now means both hard scores pass.
- Snapshots saved before this date lack `tokens_total` and still carry the removed scores; the
  report ignores scores it does not know.
- Live check on `simxai/smoke` (`out-of-scope-decline-093`, judge `glm-5.3-flash`): the five
  scores plus `completeness` appeared; `groundedness_langfuse` is absent because that turn ran no
  tool and has no earlier tool result.

## Clarification back, completeness covers clarify turns (2026-12-09)

- `clarification_behavior` is back as a soft deterministic score (code restored from commit
  3c5e1be): on a `clarify` turn no tool call may succeed first (none at all when
  `forbid_tools_before_clarification`), the answer must name every `ask_about` group; on a scenario
  with no clarify turn the agent must not be refused by the guard and ask the user. It is not a
  hard score, so `pass_rate` is unchanged.
- `completeness` no longer skips `clarify` turns. The user message gets a `<missing_input>` tag
  with the `ask_about` groups (synonyms joined by " / ", groups by ";"; empty when the scenario
  has none). The rubric's new "Clarify turns" section: the ask is covered only when the reply asks
  for each named input specifically; a guess, an unrelated question or "could you clarify?" is not.
  Clarify scores sit in `completeness_turn_<n>` for multi-turn scenarios; they are averaged into
  the scenario `completeness`.
- Not calibrated: the new section needs clarify turns in the 40-verdict check.
- rubric hash completeness.md: 1f99c907c28c303d9145c8810c8de7a7444104f44a048bbbf8232c7dfa5d1680
