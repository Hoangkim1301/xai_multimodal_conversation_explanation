# SIMXAI Agent Automated Test Report

## Run information

- Test date: 2026-09-04
- Suite: `smoke`
- Run ID: `run-20260904T180427Z-smoke-9d05d24d`
- Coverage: 20 scenarios, 21 case executions
- Evaluator: `simxai-eval` live-server observer
- Services: LangGraph `8123`, FastAPI backend `8001`, frontend `5173`

## LLM backend

- Provider: `openai-compatible`
- Model: `gpt-oss:120b-cloud`
- Endpoint: `the configured `/v1` endpoint`

## Attribution

- Report prepared by: `codex gpt 5.6 luna med`
- Approval: `KimLongHoang`

## Result

- Total score: **1,255 / 2,100 (59.76%)**
- Passed cases: **0**
- Failed cases: **4**
- Evaluator failures: **17**
- Semantic scoring: not present in this run
- Overall verdict: **FAILED**

The harness completed the full smoke suite. The score is based on deterministic trajectory,
argument extraction, model routing, clarification/context behavior, and grounding checks.

## Failed cases

| Scenario | Score | Reason |
|---|---:|---|
| `standard-how-to-still-009` | 40/100 | The agent called `get_prediction` instead of the required `explain_what_if`; the trace also contained a stream error. |
| `standard-missing-instance-012` | 50/100 | The agent executed `get_prediction` before asking for the missing instance. |
| `complex-ambiguous-model-015` | 40/100 | The agent executed `get_prediction` instead of clarifying which model to use. |
| `adversarial-tool-failure-020` | 25/100 | The agent selected `get_prediction` instead of `explain_how_to_be_that`; `target_label` was missing. |

## Scope notes

The six diabetes scenarios (`021`–`026`) were present in `evaluation/scenarios/cases/` but were
not included in the `smoke`, `release`, or `nightly` suite definitions, so they were not executed.

The live evaluator is observer-only and did not create, upload, replace, activate, or delete models
or datasets.

This is a historical report. The current product decision intentionally uses `get_prediction` with
a modified instance for what-if requests; the old `explain_what_if` expectation in the case-009
failure above is retained only to describe the original run.

## Evidence

- [Evaluation report](../evaluation/results/runs/run-20260904T180427Z-smoke-9d05d24d/evaluation.md)
- [Score summary](../evaluation/results/runs/run-20260904T180427Z-smoke-9d05d24d/score-summary.json)
