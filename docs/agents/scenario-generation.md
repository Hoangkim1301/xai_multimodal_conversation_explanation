# Scenario generation plugin (design)

> Status: step 1 built (2026-12-11): `scenario_gen/` graph, CLI, checks, stub and coding-agent
> backends, tabular classifiers only. Run `python -m scenario_gen run --models <name> --count 5
> --out runs/x [--dry-run]` from the repo root; `python -m pytest scenario_gen/tests`. Use the
> project `.venv` (system Python lacks `langfuse_eval`).
> Run through Langfuse: each run writes `suites/generated.yaml`, so `simxai-langfuse-eval push
> --scenarios <out>/scenarios --suites <out>/suites` then `run --dataset simxai/generated` works
> (checked 2026-12-11: 3 generated heart-risk cases pushed and passed on the live agent).
> Test UI (2026-12-11): graph `scenario_gen` (`scenario_gen/studio.py`, registered in
> `langgraph.json`) takes the run config as input; `frontend/src/plugins/scenario-gen/` is a plain
> React panel, shown only with `VITE_SCENARIO_GEN_ENABLED=true` (build-time). It lists models,
> runs, streams progress, shows turns, expected call and reference answer, and downloads YAML,
> manifest and `reviews.jsonl` (accept/reject kept in the browser until downloaded). Checked
> through the JS SDK against a real `langgraph dev` server (dry run and one real case); the
> panel itself was only build-checked, not clicked through.
> Not done: `review` command, image/text models, `simxai` backend, Langfuse tracing of node calls.
> Differences from the draft below: `ground_truth` runs before `generate` (the agent needs the
> target label), `reference_answer` is a second call inside the same case loop, the loop is a
> sequential self-edge, and the validator is hard-required unless `--dry-run`.

## Goal

Let anyone who clones this repo upload their own classifier, give a few seed cases, say how many
scenarios they want, and get test scenarios in the existing `langfuse_eval/scenarios/*.yaml`
format. Those run through the current Langfuse harness unchanged. For the paper this replaces
"a coding agent wrote the 341 cases" with a fixed, logged, checkable procedure. The 341 stay as
the reference set the procedure is validated against.

## Principles

1. Deterministic code owns flow, counts, slot values and ground truth (tool, arguments,
   clarify-or-call). An agent never writes `expected_output`.
2. An agent writes only text: the user turns and a reviewer-facing reference answer. Each call is
   a fresh sandbox holding only that case's JSON input.
3. Every output passes executable checks. A failed case gets one retry, then is dropped and logged.
4. The reference answer is a review aid. Scoring still uses the tool result, so no `expected_answer`
   field comes back into the schema or the judges.
5. The plugin is removable: core never imports it.

## Plugin boundary

```
scenario_gen/                       top-level package, own pyproject, tests, README
  graph.py  nodes/  checks/  backends/  cli.py
frontend/src/plugins/scenario-gen/  lazy-loaded UI module (phase 2)
```

- `scenario_gen` may import `backend/src/xai` and the model loader (the HTTP API cannot return a
  model's features and labels or run an XAI tool; verified 2026-12-11: it only lists, cards,
  activates, renames, deletes). It must not import `agent/` or `api/`.
- Core touches the plugin in three places only: one `langgraph.json` graph entry, one frontend
  route behind `VITE_SCENARIO_GEN_ENABLED`, and the `SCENARIO_GEN_ENABLED` flag in
  `scripts/start-system.ps1` and compose. Default off; with the flag off nothing imports it.
- Test for removability: build and run core tests with `scenario_gen/` absent.
- Security: the coding-agent backend runs commands on the host and the model catalog is
  unauthenticated. Keep the plugin local/trusted only; refuse the coding-agent backend from the UI
  unless explicitly enabled, as `CODING_ENABLED` does.

## Inputs

```
--models   one or more catalog names, or --all
--seeds    0..k existing scenario YAMLs (a seed is a style example plus a shape).
           Optional: with none, the run continues using only the built-in shapes and a
           built-in default style (plain, lay-user wording); the manifest records "no seeds".
--count    N total, or --per-model N (not both)
--agent    coding-agent (default) | simxai
--rng-seed fixed default, written to manifest
--yes      skip the plan confirmation
--out      output folder
```

Preflight hard-stops when: no coding-agent CLI (unless `--agent simxai`), no validator LLM, the
validator model equals the generator model, Langfuse is unreachable, or a model is missing.
Validator config: `VALIDATOR_LLM_BASE_URL/API_KEY/MODEL`, falling back to `LLM_*`, OpenAI-compatible.

## Graph

```
preflight -> load_profile -> plan -> [ generate -> ground_truth -> reference_answer -> check ] x N -> emit
                                         ^______________ retry once with failed reason ______|
```

Sequential first; `Send` fan-out with a concurrency limit later.

| Node | Type | Output |
|---|---|---|
| `preflight` | code | ok, or a list of errors and stop |
| `load_profile` | code | per selected model: modality, features (name, type, range, categories), labels, instance pool, allowed tools |
| `plan` | code, fixed RNG | `case_specs[]`: key, model, shape, per-turn intent, slots, defect type or none |
| `generate` | agent | `turns[]` (user text only) |
| `ground_truth` | code | `expected_output` (required tools with argument matchers, forbidden tools, clarification, per-turn action), metadata, budgets; also runs the real tool and keeps its result |
| `reference_answer` | agent | short plain-language answer from the tool result; for clarify cases the question to ask, built from `ask_about` |
| `check` | code + LLM | pass/fail per check |
| `emit` | code | scenario YAMLs, `manifest.json`, `funnel.json`, `references.jsonl` |

### plan

- Shapes: the intent order of each seed (its `required_tools` order; `action: clarify` means a
  clarify case) plus a built-in set (one turn per core function, ask-clarify-answer,
  out-of-scope). No seeds means built-ins only.
- Allocation: cycle the functions first, then clarify and out-of-scope cases, then repeat, so a
  small N (say 5) gives 5 different functions. Deterministic for a given rng seed.
- If N exceeds what the shapes cover without duplicates, report the shortfall before any agent call.
- Print the case table and the number of agent calls; confirm unless `--yes`.

### checks (separate pass/fail each, so the funnel shows where cases fail)

1. `schema`: YAML valid against `langfuse_eval/schemas/*.json`.
2. `slots_present`: each slot literal appears in the turn text; no extra numbers or labels.
3. `refs_exist`: instances, features, labels, files exist in the profile.
4. `no_leak`: no tool or function name in the turns.
5. `tool_executes`: the expected call runs on the real model.
6. `round_trip`: a different LLM sees only the turns, the tool list and the profile excerpt and must
   recover the same intent and slots (or the same clarify decision).
7. `reference_grounded`: every number, label and feature name in the reference answer appears in
   the tool result.

Not included in v1: dedupe, parallelism, agent-run seed analysis.

## Human validation

Separate from the pipeline: `scenario_gen review <out>` and later the UI table. Writes
`reviews.jsonl` keyed by `scenario_key` plus scenario hash (a changed scenario voids its review).

- `--review none` (default), `curate` (accept, reject, edit all), `sample` (stratified, blind: the
  automatic verdict is hidden until the rating is saved).
- Reviewers see the turns, the expected tool call and arguments, and the reference answer.
- Record: natural, expected action correct, unambiguous, plus a defect reason (ambiguous, unnatural,
  wrong ground truth, leaks tool name).

## Evidence for the paper

1. Blind human rating of a stratified sample with the 341 in the same pool: acceptance rate with a
   confidence interval, inter-annotator kappa, error rate per function.
2. Agreement of the automatic checks with human verdicts (precision and recall of `round_trip`).
3. SimXAI agent scores on generated versus the 341 for the same models: similar per-function scores
   and ranking.
4. Sensitivity: weakened agents (broken prompt, wrong tool mapping, weaker LLM) must score lower on
   the generated set, as on the 341.
5. Coverage of all core functions and clarify cases.
6. Ablation: `--agent coding-agent` versus `--agent simxai` on the same plan.
7. Funnel report per backend.

## Manifest

Git commit, seed file hashes, model catalog id and file hash, rng seed, agent name, version and
command, validator LLM id and settings, prompt hashes, per-stage funnel counts, Langfuse trace ids.
The released scenario set is frozen (LLM wording is not bit-reproducible); reproduction means
re-running the benchmark on it or re-running the pipeline on one's own models.

## Agent backends

- `coding-agent`: a CLI (`claude -p`, `opencode run`, or a configured command), one call per case in
  an empty temp directory containing only the input JSON. It must not reach the repo: that would
  expose `expected_output` and the 341. Log agent name, version, command, prompt hash and tool calls.
- `simxai`: the SimXAI agent core with a separate generator prompt, generator-only tools (profile
  lookup, instance sampler, checks) and its own model config. It must not be the production agent
  under test. Chosen explicitly, never as a silent fallback.
- No plain-LLM generation backend. The `round_trip` validator is a single plain OpenAI-compatible call.

## Build order

1. Graph and CLI, one tabular model, stub agent for tests; emitted YAMLs validate and run through
   the existing runner. Plan is deterministic (same rng seed, same plan).
2. Checks, funnel, manifest, `reference_answer`.
3. Test UI (minimal, one page, plugin module): pick models, count, optional seeds, run, live
   funnel, case table (turns, expected call, reference answer, check results) with accept or
   reject writing `reviews.jsonl`. Runs the same graph through the LangGraph server. Check the
   current `@langchain/langgraph-sdk` and AssistantUI docs first; plain React plus the SDK client
   is enough unless a chat view is wanted.
4. `review` CLI over the same `reviews.jsonl`.
5. Image and text models (slot types: file refs, token spans), then the `simxai` backend.
   The profile and plan code must stay model-agnostic from step 1; only slot types differ per
   modality.

## Open points

- Whether `metadata` in the schema allows extra keys; until checked, the reference answer lives in
  `references.jsonl`.
- Retry count, 1, is a guess.
- A concurrency limit for the coding agent once fan-out is added.
- Stochastic XAI (LIME, DiCE): fix seeds, and score tool and arguments, not numeric values.
