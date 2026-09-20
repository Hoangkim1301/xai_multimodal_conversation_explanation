# SIMXAI agent evaluation

Human-readable QA test-case specification: [evaluation/scenarios/20-test-cases.md](scenarios/20-test-cases.md).

This harness is a read-only observer of the normal running application. Upload or select models
and datasets in the app first; the evaluator does not generate, upload, replace, or delete models.
It sends scenario prompts, uploads only declared image inputs when a case needs one, records the
LangGraph stream, and scores the agent-selected model, tool trajectory, grounding, and answer.

## Quick start

Start the normal system first:

```powershell
.\scripts\start-system.ps1
```

Upload the required models and datasets through the application, then run one command:

```powershell
.\scripts\run-evaluation.ps1
```

The script validates the smoke suite, checks the running services on ports 8123 and 8001, executes
all 20 cases, performs deterministic scoring, records the observed trace, and prints the report
path. It never starts or stops the application
services and never deletes user-uploaded models.

## Scoring

- Deterministic trajectory and grounding: 70 points.
- Semantic faithfulness, coherence, and clarity: 30 points.
- Normal cases require 80; critical cases require 90.
- Hard failures and incomplete suites prevent an automatic production verdict. The runner does not
  launch a second coding-agent evaluator; the executing coding agent can inspect the saved trace.

The runner sends only the scenario user turns and declared image attachments to the XAI agent. Golden
expectations remain in the immutable artifact snapshot and are never placed in the agent prompt.

Run evaluation tests from the repository root, not from inside `evaluation/`:

```powershell
.venv\Scripts\python.exe -m pytest evaluation/tests -q
```

The tests intentionally use repository-root-relative paths. Running the same
command after changing into `evaluation/` causes paths such as
`evaluation/evaluation/schemas/...` and `evaluation/evaluation/scenarios/...`.

## Uploaded model selection

Each scenario declares one or more exact uploaded catalog names. The runner reads `GET /models`,
resolves those names without fuzzy matching, and normalizes the runtime UUIDs to scenario aliases in
the trace. The agent still chooses the model autonomously; a wrong or missing selection fails the
routing component. Missing or duplicate names stop the affected case.

## Artifacts

Reports are written below `evaluation/results/runs/<run-id>`:

```text
evaluation/results/runs/<run-id>/
  evaluation.md
  run-index.json
  score-summary.json
  cases/<case-run-id>/<scenario-id>/<repetition>/
    case.json
    trace.jsonl
    semantic-evaluations.json       # only when semantic scoring runs
    raw/                             # only with --debug
      events.jsonl
      langgraph-state-history.json
```

Normal case artifacts retain the complete observable conversation in `trace.jsonl`: chronological
`user_message`, `agent_step`, `tool_call`, `tool_result`, `assistant_message`, `error`, and
`turn_complete` events. `case.json` stores the scenario snapshot, submitted inputs, model-alias
mapping, runtime/failure details, trace hash, and scores. It never stores LangGraph final state,
checkpoint history, or a full model catalog. `run-index.json` is reference-only and contains compact
case paths; `score-summary.json` is the only run-level JSON summary.

Use `simxai-eval run --suite smoke --debug` to preserve raw LangGraph stream/state evidence for
diagnosis. Inspect `trace.jsonl` line by line for human review. Hidden chain-of-thought is neither
captured nor inferred. Semantic evaluators receive only `case.json`, `trace.jsonl`,
`semantic-rubric.md`, and `semantic-evaluation.schema.json`; their results are stored as one
`semantic-evaluations.json` array per case.

Image inputs used by cases live in `evaluation/fixtures/images/`. Add only user-approved deterministic
images there and reference them from scenario YAML.

Known product boundaries remain release-gate evidence: case 009 covers what-if
behavior through `get_prediction` with a modified instance. Image cases use the
existing `mnist_model_scripted` upload and deterministic digit-1/digit-9 inputs.
A reachable configured LLM endpoint is also required for live graph turns.

The canonical harness is currently maintained on the `feat/agent-evaluation`
branch. When integrating it with deployment or other feature branches,
preserve the canonical `evaluation/` package, schemas, scenarios, and artifact
contracts. The live evaluator must continue to observe the normal application
without creating or modifying production models and datasets.
