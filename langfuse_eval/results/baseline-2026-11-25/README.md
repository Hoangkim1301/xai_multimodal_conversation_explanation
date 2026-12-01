# Baseline: 300 scenarios on two models (2026-11-24/25)

One live run of all 300 scenarios (7 datasets) against the SIMXAI agent per model, exported with
`simxai-langfuse-eval snapshot`. Each file holds `cases` (scenario id -> input, full transcript,
expected output, scores). The same runs are stored in Langfuse as experiments.

| File | Model | Run names | Run window (local, UTC+1) |
|---|---|---|---|
| `gpt-oss-120b.json` | `gpt-oss-120b` | `gpt-oss-120b__20261124-2116…` to `…-2227…` | 2026-11-24 22:15 to 2026-11-25 02:09 |
| `qwen-3.8-27b.json` | `qwen-3.8-27b` | `qwen-3.8-27b__20261125-0118…` onward | 2026-11-25 02:18 to 07:18 |

## What produced them

- Git: branch `dev-long`, commit **`c04b2290fc20c8f408f7a936718fc9ae47c385eb`** (agent, prompt,
  scenarios and evaluators as committed at that point). Pushed to origin.
- Agent system prompt: `backend/src/config/prompts.py`, sha256 starts `8249e04a3fe10e7e`.
- Command: `run --dataset simxai/<suite> --repeat 1 --inprocess-judge` for `extreme`, `diabetes`,
  `agent-context`, `text`, `smoke`, `registered-model-coverage`, `benchmark-extra` (300 items).
- LLM gateway `https://api.siemens.com/llm/v1`; judge model `deepseek-v4-pro` (in-process scores are
  named `<judge>_inproc`).
- One repeat only, so a single case result is noisy. Do not read one case as a stable property.

File hashes (sha256, first 16 hex): `gpt-oss-120b.json` `436db6c53454e89b`,
`qwen-3.8-27b.json` `c91019b61bd11525`.

## Scores inside the files vs. the current rules

The `scores` stored in the files were computed at commit `c04b229`, where `within_budget` was a hard
score. Since 2026-11-25 (commit **`45bcbf43ef3cabb50b4dd7a77fd930512cc246da`**; see `langfuse_eval/AGENTS.md`) it is soft,
`single_model_per_turn` ignores guard-refused calls, and `clarification_behavior` ignores refusals
the agent fixed itself. Re-score without any agent run:

```powershell
.venv\Scripts\python.exe langfuse_eval/results/rescore.py `
    langfuse_eval/results/baseline-2026-11-25/gpt-oss-120b.json `
    langfuse_eval/results/baseline-2026-11-25/qwen-3.8-27b.json
```

| Rules | `gpt-oss-120b` | `qwen-3.8-27b` |
|---|---|---|
| Old (as stored, commit `c04b229`) | 275/300 (91.7%) | 257/300 (85.7%) |
| New (soft budget, refusals fixed by the agent forgiven) | 276/300 (92.0%) | 285/300 (95.0%) |

Efficiency (new rules): tool calls per case 1.46 vs 1.51, refused calls 12 vs 19, cases over the
1-call-style budgets 13 vs 35. Average latency 10.4 s vs 24.8 s per case.

## Scenario set changed after the baseline

The baseline ran 300 scenarios. The model catalog was then reduced to one classifier per task
(removed `mnist_kaggle_eager_cnn`, `sms_spam_text_classifier`, `sentiment`): 11 single-model
scenarios were dropped (018, 047-050, 067-071, 076) and 12 were changed to use the kept models (010,
014, 030, 032-038, 077, 097). The current set has 289 scenarios. To score the baseline exactly as
run, extract the scenarios of commit `050050a` and pass `--scenarios` (see `rescore.py`); scoring
the saved transcripts against the current scenarios skips the 11 dropped ones and fails the 12
changed ones, because those transcripts used the removed models.

## Known caveats

- The scenarios, budgets and agent prompt were developed against `gpt-oss-120b`, which favors it
  on efficiency measures. `qwen-3.8-27b` sends the display name as `model_id` in 14 refusals
  (the catalog lists the name before the UUID); the agent then retries with the UUID.
- Judge verdicts are not calibrated against human labels for `deepseek-v4-pro`.
- `metadata` is null in the snapshots (budgets are read from `langfuse_eval/scenarios` when
  re-scoring).
- Re-judging offline is not implemented; judging happens only inside `run --inprocess-judge`.
