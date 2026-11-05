# Evaluation Harness Guide

Read the repository-root `AGENTS.md` first. This file is the short, evaluation-specific guide for
coding agents working under `evaluation/`.

## Purpose

The harness observes the normal SIMXAI application as a black box. The user starts the frontend,
FastAPI, and LangGraph services, uploads or selects models and datasets in the application, and then
runs the evaluation command. The runner sends scenario prompts, attaches declared image inputs,
records observable stream events, and scores the resulting trace.

It must not modify production agent code, add backend instrumentation, generate fixtures, upload
models/datasets, replace user files, or delete user-uploaded models.

## Non-negotiable model rule

Use the exact uploaded model names declared by each scenario. The runner reads the existing `/models`
catalog and resolves names without fuzzy matching or guessing. If a required name is missing or
ambiguous, stop that case and report the problem. Scenario aliases are evaluator-only labels; the
agent still chooses the model autonomously from the live catalog.

The preserved local artifacts that may be manually uploaded are in:

```text
uploads_temp/evaluation-generated/
```

Do not regenerate or delete them.

## Image inputs

Deterministic image inputs live in `evaluation/fixtures/images/`. A scenario may declare an image
there as a thread-owned test attachment. This is test input setup, not model or dataset generation.

## What the harness observes

The runner captures the final assistant answer, tool calls and arguments, tool results, validation
updates, emitted custom step events, thread state/history, and stream errors. Hidden LLM
chain-of-thought is not available and must not be inferred or requested. Thread state/history is
used in memory to project the canonical trace and is persisted only with the explicit `--debug`
flag.

Normal case artifacts contain only `case.json` and the complete chronological `trace.jsonl` (plus
optional `semantic-evaluations.json`). Run-level artifacts are `evaluation.md`, compact
reference-only `run-index.json`, and `score-summary.json`; `summary.json` is not written. The
canonical trace preserves `user_message`, `agent_step`, `tool_call`, `tool_result`,
`assistant_message`, `error`, and `turn_complete` events with timing and model-alias evidence.
Deterministic scoring reconstructs its `ObservedTrace` from this persisted file and validates its
SHA-256 reference. Debug-only raw files are `raw/events.jsonl` and
`raw/langgraph-state-history.json`.

## Safe workflow

1. Start the normal application with `scripts/start-system.ps1`.
2. Upload or select the scenario models and datasets in the application.
3. Run `scripts/run-evaluation.ps1`.
4. Inspect the printed report and the explicit run directory under `evaluation/results/runs/`.

The runner connects to `http://127.0.0.1:8123` and `http://127.0.0.1:8001`; it never starts or stops
those services.

The CLI selects scenarios only through named suite manifests; it has no single-scenario selector.
For a focused diagnostic run, use a temporary one-case manifest under `scenarios/suites/` whose
`name` matches the scenario's declared suite. Keep that manifest until `score` and `report` finish,
because scoring reloads it using the suite key recorded in `run-index.json`, then remove it. A
one-case manifest's coverage is only coverage of that diagnostic subset and is not evidence that the
canonical suite or release gate passed.

## Score interpretation

Deterministic scoring covers tool selection/order, argument extraction, model routing,
clarification/context, and exact grounding. The live runner does not launch a second coding-agent
semantic evaluator; the executing coding agent inspects the saved trace and report directly.
Incomplete traces or hard failures withhold a production verdict.

Known boundaries documented in the root instructions remain release-gate evidence, including the
missing `explain_what_if` tool. Image scenarios use the existing `mnist_model_scripted` upload and
deterministic digit-1/digit-9 attachments.

The current smoke scenarios are aligned with the uploaded catalog names `heart-risk`, `sentiment`,
`diabetes_model`, and `mnist_model_scripted`. The ambiguity scenario requires two distinct
tabular classifier uploads; do not restore placeholder names such as `Deterministic Heart Risk`.

## Modality audit boundary

For a text/tabular tool audit, distinguish direct tool execution from live agent
routing. A direct probe with real text and tabular fixtures can establish that a
tool returns a modality-shaped payload, but it does not prove that the LLM selects
that tool or preserves the model alias across a modality switch. The current
discoverable non-LLM tool set has ten tools; the intended matrix also declares
`explain_what_if`, which is not discoverable until its tool and manifest are
implemented. Text `explain_how_to_be_that` additionally requires the optional
spaCy/NER and Polyjuice runtime, while text `explain_how_to_still_be_this` may
require the configured conversational LLM for candidate generation. Classify
those as runtime/dependency evidence, not as successful modality coverage.

## Context-focused scenarios

The `agent-context` suite contains multi-turn live-server scenarios whose deterministic oracles
measure tool selection, argument reuse, clarification, correction handling, model switching, and
cross-modal context. Multi-turn response checks use `response.turn_expectations` with a
`turn_index` and optional `source_tool`; this keeps an explanation answer grounded in that turn's
tool result instead of the final answer from a later follow-up. Structured payload checks accept a
supported scalar fact rather than requiring the assistant to reproduce serialized JSON. The live
observer still requires the exact catalog models declared in each scenario. Named suites normally
use the same value for the suite manifest `name` and each scenario's `suite` field; `nightly` and
`release` are intentional views over the canonical `smoke` scenarios. `evaluation/tests/test_context_corpus.py`
pins the full multi-turn scenario-ID set and the ordered `extreme` suite membership; update those
expectations whenever adding or removing multi-turn or extreme cases.
