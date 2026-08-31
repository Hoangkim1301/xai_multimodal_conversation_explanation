# SIMXAI Evaluation Suite

Standalone harness that drives the live agent (the same LangGraph server the
frontend talks to) through a fixed set of conversations and scores what it
actually does against ground truth. It does **not** import `backend/src` —
it talks to the app the same way a real user or the React frontend would,
over the LangGraph SDK and a couple of FastAPI endpoints.

## What it measures

| Metric | How | Target |
|---|---|---|
| Single-turn parsing accuracy | Did the agent call the right tool with the right arguments, in one turn? | ≥ 86% |
| Multi-turn parsing accuracy | Same, for turns 2+ in a multi-turn conversation (tests context carry-over, e.g. "why did it predict that?" after a prediction) | ≥ 88% |
| Dialogue-level accuracy | Fraction of *entire conversations* where every turn was correct | ≥ 92.5% |
| Faithfulness (LLM-as-judge) | Does the agent's natural-language response accurately reflect the raw tool result, without inventing numbers/labels? | ≥ 91% |
| Contextualization (LLM-as-judge) | Across a multi-turn conversation, does each response stay coherent with prior turns? | ≥ 90% |

Targets are from `mile_stone_and_techstack.md` (Milestone 4, Part 2).

## Files

- `test_cases.json` — the conversations to run, with ground-truth tool name
  and arguments per turn. References models by display name
  (e.g. "Diabetes Risk Classifier") — the agent resolves the actual
  `model_id` itself from the catalog in its system prompt, exactly as a real
  user would.
- `runner.py` — drives each conversation over the LangGraph SDK
  (`client.runs.wait`, one thread per conversation, one call per turn),
  extracts the tool call + final response from the resulting state, and
  scores it via `metrics.py`. Before running cases, it generates the
  synthetic multimodal dataset by default.
- `generate_multimodal_dataset.py` — creates a reproducible 1000+ row
  dataset under `evaluation/generated_datasets/multimodal_dataset/`, including tabular
  columns, text samples, generated image files, per-modality labels, and a
  combined label.
- `metrics.py` — pure scoring/aggregation logic (tool name match, argument
  match with numeric/string-case tolerance, per-level and dialogue-level
  accuracy). No network calls; unit-testable on its own.
- `eval_parsing.py` — turns raw per-turn scores into the parsing-accuracy
  report: pass/fail against the targets above, plus a breakdown of *why*
  each failing turn failed (wrong tool vs. wrong/missing arguments vs. a
  missed clarification).
- `eval_llm_judge.py` — faithfulness and contextualization scoring via a
  second LLM call per turn ("the judge"), reusing the same provider
  configuration as the agent itself (`LLM_PROVIDER`/`AGENT_MODEL`/
  `LLM_BASE_URL`/`LLM_API_KEY` env vars) but without importing the backend
  package, so this directory stays runnable standalone.

## Running it

Prerequisites: the full stack running locally (`scripts/start-system.ps1`,
or the FastAPI backend on :8001 and LangGraph server on :8123 started some
other way), and at least one model uploaded and registered so the test
cases in `test_cases.json` have something to talk to.

```powershell
# From the repository root, with the backend venv active
python -m evaluation.runner
```

By default this first deletes any existing generated dataset at the same
location, then creates a fresh one:

```text
evaluation/generated_datasets/multimodal_dataset/
  multimodal_dataset.csv
  tabular_dataset.csv
  text_dataset.csv
  image_dataset.csv
  metadata.json
  images/
```

Useful flags:

```powershell
# Generate a larger/specific synthetic dataset before evaluation
python -m evaluation.runner --dataset-rows 2000 --dataset-seed 7

# Run the evaluation without regenerating the dataset
python -m evaluation.runner --skip-dataset-generation

# Keep existing files while generating
python -m evaluation.runner --no-clean-dataset

# Run only specific cases (fast iteration while writing new ones)
python -m evaluation.runner --cases tabular_prediction_single_turn no_tool_smalltalk

# Also run the LLM-as-judge faithfulness/contextualization pass
# (adds one extra LLM call per scored turn — slower)
python -m evaluation.runner --judge

# Write the full JSON report to a file (stdout always gets the JSON too;
# the human-readable pass/fail summary goes to stderr)
python -m evaluation.runner --out evaluation/last_run_report.json

# Point at a non-default host/port
python -m evaluation.runner --langgraph-url http://localhost:8123 --api-url http://localhost:8001
```

### A note on local LLM latency

With a local Ollama model running on CPU (no GPU), a single tool-calling
turn can take several minutes — the runner uses `client.runs.wait(...)`
with no artificial timeout for exactly this reason, and the LangGraph dev
server processes one run at a time, so running the full suite serially is
expected to be slow. If you're iterating on test cases rather than doing a
full evaluation pass, use `--cases <id>` to run just the one you're working
on. A GPU-backed Ollama instance or a hosted OpenAI-compatible endpoint
(`LLM_PROVIDER=openai-compatible`) will be dramatically faster.

## Adding test cases

Add an entry to `test_cases.json`'s `cases` array. Each case is one
conversation (one thread): `level` is `"single_turn"` or `"multi_turn"`,
`turns` is a list of `{user, expected_tool, ground_truth_args}` — set
`expected_tool` to `null` for turns where no tool call should happen (small
talk), and add `"expect_clarification": true` when the agent should ask a
follow-up question instead of guessing missing arguments.

`ground_truth_args` should match exactly what the LangChain tool receives —
see `backend/src/conv/function_spec.py` for each tool's argument names, or
the individual `backend/src/agent/tools/*/tool.py` docstrings. Argument
comparison tolerates numeric-vs-string formatting differences (`148` vs
`"148"` vs `148.0`) and case/whitespace differences in strings, matching
the leniency the backend's own coercion layer already provides — it does
**not** tolerate missing/extra/semantically different keys.

## Testing the harness itself

`backend/tests/evaluation/` has unit tests for `metrics.py`, `eval_parsing.py`,
and the JSON-parsing logic in `eval_llm_judge.py` — all pure-logic, no live
server required. Run them the same way as the rest of the backend suite:

```powershell
cd backend
pytest ../evaluation  # or: pytest tests/evaluation if copied under tests/
```

These are regression tests for the scoring logic, not a substitute for
actually running `python -m evaluation.runner` against a live stack —
the whole point of this harness is to catch agent-behavior regressions
(prompt changes, routing changes, tool changes) that unit tests inside
`backend/tests/` can't see because they mock the LLM.
