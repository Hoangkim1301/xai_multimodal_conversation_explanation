# Canonical Evaluation Artifacts Implementation Plan

Goal: preserve a complete observable conversation trace for every case while removing duplicated state/catalog artifacts.

Architecture: runner writes case.json plus trace.jsonl; scoring reconstructs ObservedTrace from the canonical trace and updates case.json; run-index.json stores references only. Raw events/state are written only with --debug.

## Constraints

- Preserve user messages, safe agent steps, tool calls/results, assistant responses, timing, and errors. Do not infer hidden reasoning.
- Use exact model names, alias UUIDs, secret redaction, and schema version 2.
- Normal mode must not persist LangGraph final state/history or a full model catalog.
- Keep evaluation.md, score-summary.json, and a compact run-index.json. Do not write summary.json.

## Task 1: Canonical contracts and schemas

Files: modify evaluation/src/simxai_eval/contracts.py and evaluation/tests/test_schema_io.py; create evaluation/schemas/case-artifact.schema.json, trace-event.schema.json, and run-index.schema.json; delete run-artifact.schema.json.

- [ ] Write failing tests that a TraceEvent accepts user_message, agent_step, tool_call, tool_result, assistant_message, error, and turn_complete, while CaseArtifact rejects final_state, history, and model_catalog fields.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_schema_io.py tests/test_contracts.py -q. Expected: FAIL.
- [ ] Add strict Pydantic models TraceEvent, CaseArtifact, RunIndexEntry, and RunIndex. CaseArtifact includes scenario snapshot, public inputs, model aliases, runtime/failure, trace SHA-256 reference, deterministic result, semantic references, and verdict.
- [ ] Generate the three JSON schemas from the models and rerun the command. Expected: PASS.
- [ ] Commit: git add evaluation/src/simxai_eval/contracts.py evaluation/schemas evaluation/tests/test_schema_io.py evaluation/tests/test_contracts.py; git commit -m "feat(eval): define canonical artifact schemas".

## Task 2: Canonical trace projection and scoring replay

Files: modify evaluation/src/simxai_eval/events.py and evaluation/tests/test_events.py.

- [ ] Write a failing multi-turn test asserting event order user_message, agent_step, tool_call, tool_result, assistant_message, turn_complete; assert replay returns the original calls/results/final answer and excludes model_catalog.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_events.py -q. Expected: FAIL.
- [ ] Add build_canonical_trace(public_inputs, observations, observed_trace) and load_observed_trace(events). Project only safe custom events and validate updates; allocate monotonic sequences; preserve normalized errors and elapsed time.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_events.py tests/test_deterministic_scoring.py -q. Expected: PASS.
- [ ] Commit: git add evaluation/src/simxai_eval/events.py evaluation/tests/test_events.py; git commit -m "feat(eval): persist canonical observable traces".

## Task 3: Safe artifact updates and compact runner output

Files: modify evaluation/src/simxai_eval/artifacts.py, runner.py, tests/test_artifacts.py, and tests/test_runner.py.

- [ ] Write failing tests for ArtifactWriter.replace_json redaction/atomic replacement; normal case directory equals case.json plus trace.jsonl; debug adds raw/events.jsonl and raw/langgraph-state-history.json; infrastructure failure still has partial trace/error evidence.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_artifacts.py tests/test_runner.py -q. Expected: FAIL.
- [ ] Add create-only-safe replace_json using temporary file plus os.replace. Replace split artifact writer with writer that hashes trace.jsonl and writes initial CaseArtifact. Keep state/history in memory only until trace projection; write raw copies only for debug=True.
- [ ] Remove observations and ObservedTrace from CaseRunArtifact so they cannot enter run-index serialization.
- [ ] Re-run the command. Expected: PASS.
- [ ] Commit: git add evaluation/src/simxai_eval/artifacts.py evaluation/src/simxai_eval/runner.py evaluation/tests/test_artifacts.py evaluation/tests/test_runner.py; git commit -m "refactor(eval): write canonical case artifacts".

## Task 4: CLI index, scoring, and reports

Files: modify evaluation/src/simxai_eval/cli.py, reports.py, tests/test_cli.py, and tests/test_reports.py.

- [ ] Write failing tests that run-index entries contain relative case_path only, score validates the trace hash and scores replayed trace, --debug reaches runner, v1 index produces a clear unsupported-version error, and report creates evaluation.md but not summary.json.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_cli.py tests/test_reports.py -q. Expected: FAIL.
- [ ] Add --debug; serialize RunIndex entries only; load and validate case.json plus trace.jsonl; update case.json with deterministic score/verdict via replace_json; retain only score-summary.json and evaluation.md.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_cli.py tests/test_reports.py tests/test_aggregate.py -q. Expected: PASS.
- [ ] Commit: git add evaluation/src/simxai_eval/cli.py evaluation/src/simxai_eval/reports.py evaluation/tests/test_cli.py evaluation/tests/test_reports.py; git commit -m "refactor(eval): compact run index and reports".

## Task 5: Semantic evaluator migration

Files: modify evaluation/src/simxai_eval/evaluators/command.py, tests/test_command_evaluator.py, and tests/test_cli.py.

- [ ] Write failing tests that evaluator workspace receives only case.json, trace.jsonl, semantic-rubric.md, and semantic-evaluation.schema.json; scoring writes one semantic-evaluations.json array, not semantic-evaluation.<id>.json files.
- [ ] Run: Set-Location evaluation; python -m pytest tests/test_command_evaluator.py tests/test_cli.py -q. Expected: FAIL.
- [ ] Restrict ALLOWED_ARTIFACTS; preserve sandbox hashing, environment filtering, timeout, and JSON validation; return evaluator results to CLI and persist one array referenced from case.json.
- [ ] Re-run the command. Expected: PASS.
- [ ] Commit: git add evaluation/src/simxai_eval/evaluators/command.py evaluation/tests/test_command_evaluator.py evaluation/tests/test_cli.py; git commit -m "refactor(eval): evaluate canonical case artifacts".

## Task 6: Documentation and end-to-end verification

Files: modify evaluation/README.md, evaluation/AGENTS.md, AGENTS.md, and scripts/run-evaluation.ps1 only if debug forwarding is needed.

- [ ] Add tests proving normal cases retain complete trace categories but no raw state/catalog, and debug cases retain raw evidence.
- [ ] Run: Set-Location evaluation; python -m pytest tests -q. Expected: PASS.
- [ ] Document normal and debug layouts, how humans inspect trace.jsonl, semantic inputs, and slim run index.
- [ ] Run: Set-Location evaluation; python -m pytest tests -q; python -m simxai_eval.cli validate --suite smoke. Expected: PASS.
- [ ] With normal services already started, execute one existing live case; verify case.json, trace.jsonl, compact index, and no summary.json.
- [ ] Run git diff --check, inspect git status, and commit only scoped files.

## Self-review

The plan covers schema migration, complete trace retention, normal/debug persistence, scoring/report compatibility, semantic evaluation, documentation, focused tests, and a live smoke verification.

