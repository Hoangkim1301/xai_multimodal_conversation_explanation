# Canonical Evaluation Artifacts Design

## Goal

Reduce evaluation-result storage while preserving a complete, readable, observable conversation
trace for every case so humans and semantic evaluators can review the agent's behavior.

## Problem

The current evaluator writes raw `events.jsonl`, full `messages.json` state/history snapshots, and
several derived JSON files for every case. It then embeds each `CaseRunArtifact`, including the
observations and extracted trace, inside run-level `run-index.json`. This duplicates large LangGraph
update payloads, including unrelated model catalog and dataset metadata. `summary.json` also
duplicates `score-summary.json` exactly.

The duplication must be removed without losing user turns, observable agent steps, tool calls,
tool outputs, final answers, errors, timing, model-routing evidence, or scoring evidence.

## Normal-Mode Layout

```text
evaluation/results/runs/<run-id>/
  evaluation.md
  run-index.json
  score-summary.json
  cases/<case-run-id>/<scenario-id>/<repetition>/
    case.json
    trace.jsonl
    semantic-evaluations.json     # only when one or more semantic evaluators run
```

`summary.json` is not written. `score-summary.json` remains the authoritative aggregate summary.

### `case.json`

One redacted, integrity-hashed case record with:

- schema version, case run ID, scenario ID, repetition, thread ID, status, and start/end timestamps;
- immutable scenario snapshot;
- submitted user turn texts and declared attachment aliases;
- model-fixture alias-to-runtime-ID mapping;
- runtime duration, completed turn count, and infrastructure failure details;
- deterministic score after scoring;
- final verdict and semantic-evaluation references after semantic evaluation;
- `trace.jsonl` path, SHA-256, size, and media type.

It must not contain a LangGraph final-state object, LangGraph checkpoint history, raw update chunks,
or the full `/models` catalog.

### `trace.jsonl`

The canonical chronological, redacted record of all observable case activity. Each line has a
stable schema version, monotonic sequence, optional elapsed time, an event kind, and a payload.

Supported event kinds are:

1. `user_message` — submitted user text and attachment aliases;
2. `agent_step` — custom step events and validation/routing updates that are safe to expose;
3. `tool_call` — tool name, arguments, call ID, and selected model alias;
4. `tool_result` — tool name, payload, and matching call ID;
5. `assistant_message` — final assistant response for a turn;
6. `error` — normalized stream and infrastructure errors;
7. `turn_complete` — elapsed duration and per-turn outcome.

The trace is complete for observable agent behavior. It does not infer or request hidden
chain-of-thought, and it does not reproduce arbitrary LangGraph state snapshots.

## Run-Level Files

### `run-index.json`

Retain only run ID, suite, evaluator selection, schema version, and one compact entry per case:
case run ID, scenario ID, repetition, status, artifact directory relative to the run root, and the
relative `case.json` path. It must not embed an observation, `ObservedTrace`, model catalog,
dataset metadata, input contents, tool data, or score payload.

### `score-summary.json` and `evaluation.md`

Keep the existing aggregate score contract and human-readable run report. Update report generation
to write `evaluation.md` without writing a second aggregate JSON file.

## Semantic Evaluation

Semantic evaluators receive only `case.json`, `trace.jsonl`, `semantic-rubric.md`, and the semantic
evaluation schema. Their sandbox and mutation protections remain unchanged. The evaluator result is
persisted in `semantic-evaluations.json` as an array so multiple evaluators can be recorded without
one file per evaluator.

## Debug Mode

Add an explicit `--debug` flag to the evaluation run command. In debug mode only, preserve the
existing raw observation evidence below a `raw/` directory:

```text
raw/events.jsonl
raw/langgraph-state-history.json
```

Normal-mode scoring and reporting must not require either debug file.

## Compatibility and Safety

- New artifacts are schema version 2; existing completed runs remain readable by their existing
  commands or produce a clear unsupported-version message rather than being silently reinterpreted.
- All serialized artifacts continue through the existing secret-redaction path and retain SHA-256
  references where case integrity is recorded.
- The harness remains read-only with respect to the normal application and its uploaded models and
  datasets.
- The deterministic scorer consumes the reconstructed `ObservedTrace` from canonical artifacts,
  not raw state/history.

## Verification

Tests must cover a normal one-turn case, a multi-turn/tool case, an infrastructure failure, semantic
evaluator inputs/results, debug-mode raw files, compact run index behavior, report output without
`summary.json`, schema validation, secret redaction, and scoring from persisted canonical artifacts.
