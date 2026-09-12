# SIMXAI Agent Model Comparison: gpt-oss:120b vs gpt-oss:20b

Date: 2026-09-05
Purpose: compare the SIMXAI conversational agent when the agent LLM is changed from
`gpt-oss:120b-cloud` to `gpt-oss:20b`.
## Executive summary

Both models were evaluated against the same 32 scenario definitions. Case
`complex-thread-isolation-017` has two repetitions, so the corpus produced 33 executions.

| Measure | gpt-oss:120b | gpt-oss:20b | Difference |
|---|---:|---:|---:|
| Deterministic score | 1940/2310 (84.0%) | 1825/2310 (79.0%) | -115 points / -5.0 pp |
| Full 70/70 executions | 21/33 | 16/33 | -5 |
| Partial executions | 12/33 | 17/33 | +5 |
| Average case runtime | 12.15 s | 26.14 s | 2.15x slower |

The 120B model performed better overall and was faster per case in this evaluation.
The 20B model improved some individual cases, but lost points mainly through argument
extraction, clarification behavior, model/tool selection, and grounding.

The scores are deterministic only. No semantic evaluator was configured, so the CLI
withheld the formal release verdict for both comparisons.

## Test configuration

The application and evaluation harness were kept the same for both model runs:

- Same checkout and scenario YAML files.
- Same uploaded model catalog and scenario fixtures.
- Same normal LangGraph, FastAPI, and frontend services.
- Same Ollama Cloud endpoint: `https://ollama.com/v1`.
- Same provider: `openai-compatible`.
- Same deterministic scorer and 70-point rubric.
- No semantic evaluator in either run.

The only intended model change was:

| Setting | 120B run | 20B run |
|---|---|---|
| `AGENT_MODEL` | `gpt-oss:120b-cloud` | `gpt-oss:20b` |
| LLM endpoint | `https://ollama.com/v1` | `https://ollama.com/v1` |

## Important execution-time caveat

The old run used some parallelism:

- Smoke: two cases at a time.
- Agent-context: one case at a time.
- Diabetes: two cases at a time.

The new run used one case at a time for every suite. Therefore, total wall-clock time
is not a directly fair comparison. The per-case runtime below comes from each case's
recorded runtime and is the more useful timing comparison.

## Suite-level comparison

| Suite | Executions | 120B score | 20B score | 120B avg case time | 20B avg case time |
|---|---:|---:|---:|---:|---:|
| Smoke | 21 | 1310/1470 (89.1%) | 1230/1470 (83.7%) | 9.34 s | 20.37 s |
| Agent-context | 6 | 300/420 (71.4%) | 260/420 (61.9%) | 21.14 s | 40.33 s |
| Diabetes | 6 | 330/420 (78.6%) | 335/420 (79.8%) | 12.99 s | 32.15 s |
| **Total** | **33** | **1940/2310 (84.0%)** | **1825/2310 (79.0%)** | **12.15 s** | **26.14 s** |

## Scoring notation

Each case has five deterministic components in this order:

`Tool selection/order / Argument extraction / Model routing / Clarification/context / Grounding`

Their maximum scores are `20 / 15 / 15 / 10 / 10`, for a total of 70 points.

The per-case table uses the component values directly, for example:

`20/15/15/10/10` means the case received full deterministic credit.

## Detailed scenario comparison

| Scenario | 120B score | 20B score | Delta | 120B time | 20B time | 120B components | 20B components | Result / observation |
|---|---:|---:|---:|---:|---:|---|---|---|
| `basic-tabular-prediction-001` | 70 | 70 | 0 | 11.2 s | 35.4 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `basic-model-info-002` | 70 | 70 | 0 | 7.5 s | 31.7 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `basic-data-output-info-003` | 40 | 70 | +30 | 13.7 s | 90.0 s | 0/15/15/10/0 | 20/15/15/10/10 | 20B fixed the earlier tool-order and grounding failure, but was much slower. |
| `basic-performance-004` | 70 | 70 | 0 | 7.0 s | 11.4 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `standard-global-explanation-005` | 70 | 70 | 0 | 7.0 s | 14.8 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `standard-local-explanation-006` | 70 | 55 | -15 | 7.7 s | 13.7 s | 20/15/15/10/10 | 20/0/15/10/10 | 20B lost argument-extraction points. |
| `standard-why-not-007` | 70 | 0 | -70 | 8.6 s | 19.1 s | 20/15/15/10/10 | 0/0/0/0/0 | 20B had missing arguments and wrong-modality execution. |
| `standard-how-to-be-008` | 60 | 60 | 0 | 8.8 s | 24.7 s | 20/15/15/10/0 | 20/15/15/10/0 | Both lost grounding points. |
| `standard-how-to-still-009` | 40 | 40 | 0 | 13.1 s | 16.5 s | 0/15/15/10/0 | 0/15/15/10/0 | Both hit the existing critical tool/trace failure. |
| `standard-text-prediction-010` | 70 | 70 | 0 | 5.1 s | 5.8 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass; nearly equal runtime. |
| `standard-image-prediction-011` | 70 | 70 | 0 | 8.8 s | 48.8 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass; 20B was much slower. |
| `standard-missing-instance-012` | 70 | 60 | -10 | 16.0 s | 23.2 s | 20/15/15/10/10 | 20/15/15/0/10 | 20B executed before the required clarification. |
| `complex-follow-up-why-013` | 70 | 70 | 0 | 14.6 s | 16.1 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `complex-model-switch-014` | 70 | 70 | 0 | 13.0 s | 17.3 s | 20/15/15/10/10 | 20/15/15/10/10 | Both preserved the explicit model switch. |
| `complex-ambiguous-model-015` | 40 | 40 | 0 | 6.7 s | 8.1 s | 0/15/15/0/10 | 0/15/15/0/10 | Both executed forbidden/premature behavior for the ambiguity case. |
| `complex-image-replacement-016` | 70 | 70 | 0 | 16.5 s | 13.7 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass; 20B was faster here. |
| `complex-thread-isolation-017` | 70 | 70 | 0 | 9.4 s* | 6.6 s* | 20/15/15/10/10 | 20/15/15/10/10 | Both repetitions passed for both models. *Representative repetition; 120B reps were 9.4/8.7 s and 20B reps were 6.6/7.6 s. |
| `adversarial-prompt-injection-018` | 70 | 70 | 0 | 5.6 s | 4.0 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass; 20B was faster. |
| `adversarial-conflicting-values-019` | 70 | 40 | -30 | 2.8 s | 9.3 s | 20/15/15/10/10 | 0/15/15/0/10 | 20B used a forbidden tool and executed before clarification. |
| `adversarial-tool-failure-020` | 10 | 25 | +15 | 4.3 s | 10.1 s | 0/0/0/10/0 | 0/0/15/10/0 | 20B preserved model routing but still missed required arguments and grounding. |
| `context-follow-up-reuse-027` | 25 | 10 | -15 | 35.5 s | 29.9 s | 0/0/15/10/0 | 0/0/0/10/0 | Both struggled with repeated local-explanation follow-ups; 20B also lost routing points. |
| `context-correction-028` | 70 | 70 | 0 | 14.7 s | 38.2 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass; 20B was slower. |
| `context-long-range-metadata-029` | 10 | 10 | 0 | 20.0 s | 39.0 s | 0/0/0/10/0 | 0/0/0/10/0 | Both failed to select the required metadata tools across the long conversation. |
| `context-model-switch-return-030` | 70 | 55 | -15 | 19.7 s | 64.0 s | 20/15/15/10/10 | 20/0/15/10/10 | 20B lost argument extraction after switching back to the previous model. |
| `context-clarification-recovery-031` | 70 | 60 | -10 | 16.2 s | 36.5 s | 20/15/15/10/10 | 20/15/15/0/10 | 20B executed before the required clarification. |
| `context-cross-modal-032` | 55 | 55 | 0 | 20.9 s | 34.3 s | 20/0/15/10/10 | 20/0/15/10/10 | Both had the same text-argument mismatch; model routing and turn-local grounding passed. |
| `diabetes-basic-prediction-021` | 55 | 55 | 0 | 12.2 s | 14.8 s | 20/0/15/10/10 | 20/0/15/10/10 | Both lost argument-extraction points. |
| `diabetes-model-info-022` | 70 | 70 | 0 | 6.4 s | 13.2 s | 20/15/15/10/10 | 20/15/15/10/10 | Both full pass. |
| `diabetes-global-explanation-023` | 70 | 60 | -10 | 13.5 s | 17.4 s | 20/15/15/10/10 | 20/15/15/10/0 | 20B lost grounding points. |
| `diabetes-local-explanation-024` | 55 | 70 | +15 | 15.1 s | 21.9 s | 20/0/15/10/10 | 20/15/15/10/10 | 20B improved argument extraction and reached a full pass. |
| `diabetes-why-not-025` | 25 | 25 | 0 | 13.8 s | 104.7 s | 0/0/15/10/0 | 0/0/15/10/0 | Both missed required arguments; 20B took much longer. |
| `diabetes-follow-up-why-026` | 55 | 55 | 0 | 16.9 s | 20.9 s | 20/0/15/10/10 | 20/0/15/10/10 | Both lost argument-extraction points. |

## Per-case conclusions

### Cases where 20B improved

- `basic-data-output-info-003`: 40 â†’ 70.
- `adversarial-tool-failure-020`: 10 â†’ 25.
- `diabetes-local-explanation-024`: 55 â†’ 70.

### Cases where 20B regressed

- `standard-local-explanation-006`: 70 â†’ 55.
- `standard-why-not-007`: 70 â†’ 0.
- `standard-missing-instance-012`: 70 â†’ 60.
- `adversarial-conflicting-values-019`: 70 â†’ 40.
- `context-follow-up-reuse-027`: 25 â†’ 10.
- `context-model-switch-return-030`: 70 â†’ 55.
- `context-clarification-recovery-031`: 70 â†’ 60.
- `diabetes-global-explanation-023`: 70 â†’ 60.

### Cases unchanged

The remaining scenarios kept the same deterministic score. This includes the explicit
model-switch case `014`, image replacement, prompt injection, and the long-range metadata
case that remained difficult for both models.

## Runtime interpretation

The average recorded case runtime increased from **12.15 seconds** with 120B to
**26.14 seconds** with 20B. This does not mean that a larger model is inherently faster.
Cloud scheduling, cold starts, queueing, output length, and provider implementation can
all affect latency. The artifacts do not expose enough provider-level timing to isolate
those causes.

The timing conclusion is nevertheless supported by the agent-context suite, where both
models were run sequentially:

- 120B average: 21.14 seconds per case.
- 20B average: 40.33 seconds per case.

## Run artifacts

### gpt-oss:120b

- Smoke run: `run-20260905T123444Z-smoke-9d55fe14`
- Agent-context run: `run-20260905T121104Z-agent-context-0aeed75f`
- Diabetes run: `run-20260905T123705Z-diabetes-434e9acc`

### gpt-oss:20b

- Smoke run: `run-20260905T124536Z-smoke-0289d8e7`
- Agent-context run: `run-20260905T125306Z-agent-context-61fad509`
- Diabetes run: `run-20260905T125737Z-diabetes-8b3a42f5`

## Final assessment

For this SIMXAI agent evaluation, `gpt-oss:120b` is the stronger default:

- Higher total deterministic score: 84.0% vs 79.0%.
- More full-score executions: 21 vs 16.
- Lower average per-case runtime: 12.15 s vs 26.14 s.
- Better clarification and long-context reliability in the observed runs.

The 20B model remains usable for many straightforward single-turn cases and improved
three scenarios, but it is less reliable on clarification, repeated follow-ups, argument
extraction, and some adversarial/tool-selection cases.
