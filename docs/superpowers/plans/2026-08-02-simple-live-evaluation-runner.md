# Simple Live Evaluation Runner Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make evaluation a read-only observer of the normal running application: the user uploads or reuses models and datasets, then runs one script that sends prompts, attaches declared test images, observes traces, scores routing/behavior, and reports results.

**Architecture:** The runner connects to the normal LangGraph service on port 8123 and FastAPI service on port 8001. Scenario model entries resolve exact names from `GET /models`; the runner never uploads, generates, replaces, or deletes models or training data. Image files remain local evaluation inputs and may be uploaded only as thread-owned test attachments.

**Tech Stack:** Python 3.10+, Pydantic, httpx, LangGraph SDK, PowerShell, YAML scenario contracts.

## Global Constraints

- Do not modify production backend/frontend code or add evaluation-only backend instrumentation.
- Do not generate or silently replace `.pkl`, `.pt`, CSV, image, or metadata artifacts.
- Do not fuzzy-match or guess model names; missing or ambiguous exact matches fail the case.
- Preserve the existing 70-point deterministic and 30-point semantic scoring contracts.
- Use the normal app services at `http://127.0.0.1:8123` and `http://127.0.0.1:8001`.
- Preserve user-uploaded models and datasets; evaluator cleanup may remove only its own temporary image instances and threads.

### Task 1: Replace model uploads with read-only catalog resolution

**Files:**
- Modify: `evaluation/src/simxai_eval/contracts.py`
- Modify: `evaluation/src/simxai_eval/api_client.py`
- Modify: `evaluation/src/simxai_eval/runner.py`
- Modify: `evaluation/tests/test_api_client.py`
- Modify: `evaluation/tests/test_runner.py`

- [ ] Add an exact `catalog_name` field to model setup entries and reject duplicate/ambiguous catalog matches.
- [ ] Add `GET /models` client support and resolve each scenario alias to an existing model ID.
- [ ] Remove model/training-data upload and model deletion from scenario execution.
- [ ] Keep UUID-to-alias normalization so deterministic routing scoring still verifies the model the agent selected.
- [ ] Preserve temporary thread/image cleanup and write catalog-resolution evidence into the case artifacts.
- [ ] Add tests proving exact resolution, missing-model failure, duplicate-name failure, and no model-upload/delete calls.

### Task 2: Move image inputs into a dedicated folder

**Files:**
- Create: `evaluation/fixtures/images/README.md`
- Move: `evaluation/.generated/fixtures/bright-square.png` to `evaluation/fixtures/images/bright-square.png`
- Move: `evaluation/.generated/fixtures/dark-square.png` to `evaluation/fixtures/images/dark-square.png`
- Modify: image scenario YAML files under `evaluation/scenarios/cases/`

- [ ] Keep image files as explicit scenario attachments.
- [ ] Make attachment setup upload only the declared image to the test thread; never generate or upload models.
- [ ] Document where users can add more test images and how aliases map to scenario attachments.

### Task 3: Update scenarios to exact uploaded model names

**Files:**
- Modify: all model-bearing YAML files under `evaluation/scenarios/cases/`
- Modify: `evaluation/scenarios/20-test-cases.md`

- [ ] Replace generated file paths and metadata/training-data upload fields with exact `catalog_name` values.
- [ ] Keep model aliases only as evaluator labels; never include model IDs in user prompts.
- [ ] Preserve the expected routing oracle, including clarification for ambiguous compatible models.
- [ ] Update documentation to explain that the named models must already exist in the running application.

### Task 4: Add the single live evaluation command

**Files:**
- Create: `scripts/run-evaluation.ps1`
- Modify: `evaluation/src/simxai_eval/cli.py`
- Modify: `evaluation/README.md`
- Modify: `evaluation/AGENTS.md`

- [ ] Make the PowerShell script validate the smoke suite, run against ports 8123/8001, score deterministic behavior, invoke the configured semantic evaluator internally, generate the report, and print the run/artifact paths.
- [ ] Remove the public evaluator-selection flag from the workflow; keep adapter support internal to the committed evaluator configuration.
- [ ] Fail early with a clear message when services are unreachable or required uploaded models are missing.
- [ ] Document the two-command workflow: start the normal system, then run this script.

### Task 5: Remove obsolete generation/isolation tooling

**Files:**
- Delete: `scripts/start-evaluation-system.ps1`
- Delete: `scripts/stop-evaluation-system.ps1`
- Delete: `evaluation/scripts/build_fixtures.py`
- Delete: `evaluation/fixtures/fixture-spec.yaml`
- Delete: `evaluation/tests/test_build_fixtures.py`
- Modify: `.gitignore`

- [ ] Remove references to isolated service runs and automatic fixture generation.
- [ ] Keep `uploads_temp/` user-owned and untouched by evaluation.
- [ ] Ensure no production source files are changed by the cleanup.

### Task 6: Verify the simplified workflow

- [ ] Run evaluation unit tests from `evaluation/` with the project virtual environment.
- [ ] Run suite validation and confirm all 20 scenario schemas remain valid.
- [ ] Run `git diff --check`.
- [ ] Confirm the runner makes no model upload/delete requests in tests.
- [ ] Report that a live run still requires the normal services and user-uploaded models.
