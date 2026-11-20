# AGENTS.md — Multimodal Conversational XAI Agent

> Coding agent rules and project context. Read scoped `AGENTS.md` files in subdirectories before work in that area.

---

## CRITICAL: Documentation Fetching Rule for Coding Agents

**This project uses niche, fast-evolving libraries (LangGraph, AssistantUI, langchain-ollama, @assistant-ui/react-langgraph). Your training data WILL be outdated or incomplete for these.**

Before writing ANY code that touches these libraries, you MUST:

1. **Fetch the official docs** using `webfetch` or `websearch`:
   - LangGraph: https://langchain-ai.github.io/langgraph/
   - AssistantUI: https://www.assistant-ui.com/
   - @assistant-ui/react-langgraph: https://www.assistant-ui.com/docs/runtimes/langgraph
   - @langchain/langgraph-sdk: https://www.npmjs.com/package/@langchain/langgraph-sdk
   - langchain-ollama: https://python.langchain.com/docs/integrations/chat/ollama/
   - FastAPI: https://fastapi.tiangolo.com/

2. **Never guess API signatures** — if unsure about a function's parameters, return type, or import path, LOOK IT UP. Wrong imports and incorrect API calls are the #1 source of bugs in this codebase.

3. **Check existing code patterns first** — look at how similar functionality is implemented in adjacent files before writing new code.

4. **Verify before claiming correctness** — after writing code, run the relevant tests (`pytest` for backend, `npm run build` for frontend) to confirm it actually works.

**Why this matters**: LangGraph and AssistantUI are young libraries with frequent breaking changes. The coding agent's training data may reference old APIs (e.g., CopilotKit patterns, pre-0.3 LangGraph, older AssistantUI versions). Always verify against current documentation.

---

## Self-Maintaining AGENTS.md Rule

**After completing a task**, if you discovered something about the codebase that isn't documented in AGENTS.md — a new gotcha, pattern, convention, architectural decision, or corrected assumption — **append it to the appropriate section** before finishing. The agent that discovers a pattern is the best one to document it.

- Root `AGENTS.md`: global rules, stack, constraints, gotchas that span subsystems
- `backend/AGENTS.md`: backend-specific patterns, LangGraph/FastAPI conventions, XAI method gotchas
- `frontend/AGENTS.md`: AssistantUI/React patterns, component conventions, Vite config

**What to document**: anything that would save the next agent session from hitting the same wall. If you had to read 3 files to figure out how something works, write that down.

---

## Project Overview

This project implements a full **LLM-based Explainable AI (XAI) conversational agent** as a web application. Users upload a black-box classifier (`.pkl`) and interact through natural conversation to get explanations across multiple modalities (text, image, tabular data).

Based on the **SIMXAI framework** (EMNLP 2026) — replacing traditional GUS-style pipelines with a **single tool-calling LLM** that bridges users to external XAI resources.

**Primary goal**: research demo — prove the SIMXAI conversational XAI workflow functions correctly, measured via parsing/faithfulness/context metrics.

## Architecture

### High-Level Flow

```
User Query
    |
AssistantUI (React) → useXAIRuntime() → @langchain/langgraph-sdk Client
    |
LangGraph Server (port 8123) — POST /threads/{id}/runs/stream
    |
LangGraph Orchestrator (agent/graph.py — StateGraph, conditional routing)
    |
SIMXAI Algorithm 1 (6-step loop; steps 1-3 and 6 by the LLM, step 4 by XAIToolGuard + conv/validator.py, step 5 by the tool call)
    |→ Decides tool use → Selects function → Extracts args → Clarifies if needed
    |
XAI Tool Wrappers (agent/tools/<name>/tool.py — convention-based discovery, no manifests)
    |
Pure Python XAI Methods (backend/src/xai/ — SHAP, LIME, Grad-CAM, DiCE)
    |
Tool result → SSE stream → AssistantUI makeAssistantToolUI components
    |
User sees natural language response + interactive XAI visualization
```

Tool trace: `frontend/src/components/Chat/AssistantReasoningMessage.jsx` shows each tool call's arguments and result as JSON in a collapsed "Tool trace" under the call, and reasoning in the existing collapsible disclosure. The backend still emits custom `step` events, but the UI does not show them.

### Layered Architecture (3 independence boundaries)

| Layer | Purpose | Framework deps |
|-------|---------|----------------|
| `xai/` | Framework-pure XAI methods | None (pandas/numpy/sklearn/torch only) |
| `conv/` | SIMXAI 6-step algorithm | None (pure Python + pydantic) |
| `agent/` | LangGraph orchestration (thin) | LangGraph, LangChain |
| `api/` | FastAPI routes (non-agent) | FastAPI |

**Non-negotiable**: `xai/` and `conv/` MUST NOT import LangGraph/LangChain/FastAPI. `agent/` MUST NOT import from `api/`.

## Tech Stack (Summary)

| Layer | Choice |
|-------|--------|
| Agent orchestration | LangGraph (StateGraph) |
| LLM backend | `langchain-ollama` or OpenAI-compatible client |
| Backend API | FastAPI (port 8001) |
| Agent-UI Protocol | LangGraph SDK SSE (port 8123) |
| Frontend | React 18 + Vite 5 + Tailwind + AssistantUI |
| XAI libraries | SHAP, LIME, Alibi (DiCE), Captum |

**Ports**: LangGraph Server `8123`, FastAPI `8001`, Vite `5173`

**LLM config**: `LLM_PROVIDER` (ollama/openai-compatible), `LLM_BASE_URL`, `LLM_API_KEY`, `AGENT_MODEL`

For local PowerShell startup, `scripts/start-system.ps1` loads those four settings
from the repo-root `.env` when they are not already set in the process environment.
Explicit script parameters take precedence. Do not configure local startup through
`start-system.local.ps1`; `.env.example` is the template.

## Core Function Set (10 Functions)

All functions are **data and model-agnostic** — they apply across datasets and models.

| # | Function | Purpose |
|---|----------|---------|
| 1 | `get_prediction(instance)` | Return model prediction |
| 2 | `get_global_explanation()` | Explain overall model behavior |
| 3 | `get_local_explanation(instance, prediction_label)` | Explain specific prediction |
| 4 | `explain_why_not(instance, expected_label)` | Why not predicted label Y |
| 5 | `explain_how_to_be_that(instance, target_label)` | Counterfactual: changes to get target |
| 6 | `explain_how_to_still_be_this(instance)` | Changes that preserve prediction |
| 7 | `get_model_performance(metric)` | Model performance metrics |
| 8 | `get_data_information()` | Dataset details |
| 9 | `get_model_information()` | Model description, strengths, limits |
| 10 | `get_output_information()` | Output label meaning |

What-if requests are intentionally handled by `get_prediction(instance)` with
the requested modified instance. There is no separate `explain_what_if` tool.

## Core Algorithm (6-Step Loop)

```
1. Decide — does this need an XAI tool call?
2. Select — which of the 10 functions matches the intent?
3. Extract — pull arguments from query + dialogue history
4. Clarify — if args missing: check history → ask user
5. Execute — call the tool
6. Generate — translate tool output → natural language response
```

Clarification (step 4) is handled by the model inside the `create_agent` loop: the guard middleware refuses invalid tool calls, and the model asks the user in its own reply — not a `while` loop.

## Implementation Phases

| Phase | Status | Scope |
|-------|--------|-------|
| 1. XAI Method Selection | Done | SHAP/LIME/Grad-CAM/DiCE integration |
| 2. Callable Functions | Done | 10 tool functions with validation |
| 3. Web Application | Done | FastAPI + AssistantUI frontend |
| 4. Evaluation & Testing | Implemented, release-gated | 20-scenario observer harness, deterministic scoring, optional semantic review |
| 5. Limited-User Deployment | Implemented, not fully verified | Docker Compose, Nginx proxy, GHCR workflow, single-node runtime |

## Key Design Principles

1. **Faithfulness** — Responses grounded in XAI outputs, no hallucinations
2. **Context-Awareness** — Full dialogue history for argument resolution
3. **Model/Data Agnostic** — Functions work across any classifier and dataset
4. **Layer Independence** — `xai/` and `conv/` have zero framework dependencies
5. **Natural Conversation** — Multi-turn with follow-ups and clarifications

## Current State

**Fully functional demo.** The 10 core XAI functions work end-to-end, plus the optional `get_llm_opinion` tool (11 tools registered in total). Backend serves convention-based tool discovery, model CRUD, training data upload, and instance upload.

Model-scoped documentation search (`glob_model_knowledge` / `grep_model_knowledge`) is **not** in the codebase. Do not document or call these tools as available; restoring them is a new feature. The git history (`0532392`, `6938bda`) is the reference if it is revived. The agent has no file-search or shell tools today.

Model file uploads accept `.pkl` and `.pt` only. Both are deserialized by code-executing loaders (see Model Upload Inspection below). The model catalog and API are unauthenticated; keep the deployment within the trusted private/limited-user boundary. Public multi-user exposure requires a separate authentication, ownership, and quota design.

Title generation uses the standard AssistantUI `generateTitle` adapter pattern — a FastAPI endpoint (`POST /title`) is called after the first exchange, not a graph node. This avoids `messages/*` event leaks from internal LLM calls.

Backend tests assume the `backend/` directory is on `PYTHONPATH`. Run them from `backend/` or use `scripts/test-backend.ps1`; invoking `pytest backend/tests ...` from the repo root causes `ModuleNotFoundError: src`.

Image-facing tools (`get_prediction`, `get_local_explanation`, `explain_why_not`) require an explicit uploaded `instance_id`. Do not rely on a "latest uploaded image" fallback because persisted instance state can leak across sessions/tests and produce misleading modality errors.

Transformer text attention explanations may need an eager-attention retry. Recent Hugging Face / PyTorch defaults can return no attentions under SDPA for `output_attentions=True`, so `src/xai/text.py` includes an eager fallback via `set_attn_implementation("eager")`.

The canonical evaluation suite is implemented under `evaluation/`. It is an
external black-box observer of the normal application, so it does not require
`routes/explain.py` or production instrumentation. Run its tests from the
repository root with `python -m pytest evaluation/tests -q`; running them from
inside `evaluation/` breaks tests that intentionally use root-relative paths.
If the local `simxai_eval` package is not installed in the active interpreter,
set `PYTHONPATH=evaluation/src` for that test command; the installed
`simxai-eval` CLI remains usable independently.

The evaluation suite is release-gated rather than release-complete. What-if
scenarios use `get_prediction` with a modified instance; a live release verdict
also requires a reachable configured LLM endpoint plus the exact uploaded model
catalog declared by the scenarios.

The Docker deployment is limited-user, single-node production. It uses the
LangGraph in-memory runtime with file-backed persistence and must run exactly
one agent container. Reconcile the canonical evaluation branch with newer
`main` deployment changes carefully: a merge that removes `evaluation/` loses
the canonical harness.

### Image-only server deployment

Server operators use `deploy/compose.yaml` together with an external
server-side env file such as `/opt/simxai/simxai.env`. The production manifest
intentionally has no `build:` sections or source-code bind mounts: updates are
performed by pulling the published GHCR images and recreating the services
with `docker compose up -d --no-build`. The root `docker-compose.yml` remains
the local-build configuration. Keep the named upload and LangGraph volumes
when updating the deployment.

### CI quality-gate conventions

Backend/frontend/evaluation validation lives only in
`.github/workflows/reusable-validation.yml`; `container-images.yml` calls it
and image builds `needs: validate`. Do not copy those steps back into other
workflows. Staging deploy is gated by `verify-required-ci`
(`scripts/ci/verify-required-workflows.sh`), which checks the exact commit SHA.
Required-check names for branch protection are `validate / <job>` plus
`Secret scan`; verify them in the GitHub settings. Run Ruff locally with
`--config backend/pyproject.toml`, otherwise it reports false errors.

The separate `.github/workflows/quality-security.yml` workflow runs full-scope
Ruff lint and formatting checks over `backend/`, `evaluation/`, and `scripts/`;
`compileall` and `pip check` also run globally. Frontend ESLint, tests, and
build run repository-wide, while npm audit currently covers production
dependencies only. Python/frontend type checks and all-dependency audits are
not yet CI gates. Do not use `npm audit fix --force`; development-toolchain
major upgrades need a separate compatibility review. Third-party actions in
this workflow are pinned to reviewed commit SHAs.
Branch protection, required checks, code-owner review, and secret-scanning
push protection are GitHub repository settings and must be verified there;
they cannot be inferred from workflow YAML alone.

The `Container Images` Trivy gate fails the PR when an image has a fixable
CRITICAL/HIGH finding not listed in `.trivyignore`. The scan steps use
`continue-on-error`, so they show `success` in the UI; only the final
`Enforce vulnerability gate` step is red. The findings are in the uploaded
`image-supply-chain-<sha>` artifact (`trivy-*.txt`), not in the step log
(`gh run download <run> -n image-supply-chain-<sha>`). New advisories can break
an unchanged branch. Reproduce locally by building the image and running
`aquasec/trivy:0.70.0 image --severity CRITICAL,HIGH --ignore-unfixed --ignorefile`
with the docker socket mounted. A `msgpack 1.1.2` finding is pip's vendored copy,
not the app's own msgpack.

Automatic Dependabot update PRs are intentionally not configured. Dependency
vulnerability scanning remains a separate CI requirement; branch protection,
required checks, code-owner review, and secret-scanning push protection are
GitHub repository settings and must be verified there rather than inferred
from workflow YAML alone.

### Standalone single-container image (first-run setup)

`Dockerfile.standalone` builds one image that runs nginx (frontend and `/api`,
`/langgraph` routing), the FastAPI backend, and the LangGraph agent under
supervisord (`docker/standalone/`). It is for one-command local use:

```bash
docker build -f Dockerfile.standalone -t simxai-standalone:local .
docker run -d --name simxai -p 8080:8080 -v simxai-data:/data simxai-standalone:local
```

- All state lives in the `/data` volume: uploads (`/data/uploads`), LangGraph threads
  (`/data/langgraph`), and the LLM setup file (`/data/config/llm.json`, mode 0600). Keep the
  volume across upgrades.
- On first visit the frontend's `SetupGate` shows the LLM setup window. It calls
  `GET /api/setup/status` and `POST /api/setup/llm`; the POST probes the endpoint and saves
  only if it is reachable (or the user chooses "Save anyway"). The app shows no chat until a
  connection exists. Later changes use the sidebar's "LLM connection" dialog.
- The setup file overrides `LLM_*` / `AGENT_MODEL` env vars. The env vars are the fallback, so
  Compose deployments that set them skip the setup window (`config_source()` reports
  `environment`).
- The setup endpoints are unauthenticated like the rest of the API. The image is for the
  trusted local/limited-user boundary, not public exposure.
- The image is built and smoke-tested by the `standalone-image` job in
  `.github/workflows/container-images.yml` and pushed to
  `ghcr.io/<owner>/xai-multimodel-conversation-explaination-standalone`. It is private
  until the repository is published; collaborators log in with a token that has `read:packages`.
  The README section "Run with one Docker command" is the user-facing run guide.
- The setup form never fills in the endpoint, model or key. Example placeholder text is allowed.
  The API key is optional for `openai-compatible`; when it is empty, `client_api_key()` in
  `runtime_config.py` supplies a placeholder so the client library accepts the value.

### University GPU Server LLM Configuration

Docker Compose runs the SIMXAI `frontend`, `backend`, and `agent` services; it
does not start or manage the university's GPU-hosted LLM. The `backend` and
`agent` containers receive `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, and
`AGENT_MODEL` from the deployment `.env` file.

- For vLLM or another OpenAI-compatible server, use
  `LLM_PROVIDER=openai-compatible` and an endpoint such as
  `LLM_BASE_URL=http://SERVER_INTERNAL_IP:8000/v1`.
- For Ollama, use `LLM_PROVIDER=ollama` and an endpoint such as
  `LLM_BASE_URL=http://SERVER_INTERNAL_IP:11434`.
- `AGENT_MODEL` must exactly match the model name served by the LLM. Do not
  guess the endpoint, port, provider, model name, or authentication method;
  obtain them from the university server administrator and verify the endpoint
  before starting SIMXAI.
- Inside a container, `localhost` refers to that container, not the Docker host.
  Do not use `localhost` for a host-managed LLM. Use a Docker-reachable internal
  hostname/IP, or explicitly configure a Docker host-gateway alias.
- Keep the LLM endpoint on a university-private network where possible. Never
  commit its credentials: put `LLM_API_KEY` only in the server-side `.env` or an
  approved secret manager.

---

## Coding Standards

- Python 3.10+, type hints on all public functions
- JavaScript (not TypeScript) for frontend
- 4-space indent, max 100 char lines, double-quoted strings
- `snake_case` Python, `PascalCase` classes, `camelCase` JS
- Tool functions return error strings (don't raise) so LLM relays gracefully

## Git Rules

- Feature branches: `feat/short-name`, `fix/short-name`
- Conventional commit messages
- **Never `git add .`** — commit specific files only
- **Use the `gh` CLI for GitHub operations** (PRs, issues, checks), always with
  `--repo Hoangkim1301/xai_multimodel_conversation_explaination`. Run `gh auth status` first: the
  active account must be `Hoangkim1301`. The second keyring account (`kim-x-long-hoang_SAGCP`) has
  an invalid token; never switch to it. Example (verified 2026-11-20):
  `gh pr create --repo Hoangkim1301/xai_multimodel_conversation_explaination --base main --head <branch> --body-file <file>`.
  The GitHub MCP tools are no longer the default: their token failed on branch listing and PR
  creation (`403 Resource not accessible by personal access token`, `not all refs are readable`).

## Security

- **Never commit `.env`, API tokens, or `.pkl` model files**
- User-uploaded `.pkl` is inherently untrusted
- Sanitize upload filenames, validate file uploads

## Source Documents

| File | Description |
|------|-------------|
| `documents/project_description_and_sseed_paper/project_task_description.md` | FoPra task description |
| `documents/project_description_and_sseed_paper/project_instructions.md` | Implementation instructions, phases, evaluation |
| `documents/project_description_and_sseed_paper/simXAI.md` | SIMXAI paper (EMNLP 2026) |

## External Resources

- SIMXAI source code: https://anonymous.4open.science/r/SimXAI-CB30/
- LangGraph docs: https://langchain-ai.github.io/langgraph/
- AssistantUI docs: https://www.assistant-ui.com/
- @assistant-ui/react-langgraph: https://www.assistant-ui.com/docs/runtimes/langgraph
- SHAP: https://github.com/slundberg/shap
- LIME: https://github.com/marcotcr/lime
- Alibi: https://github.com/SeldonIO/alibi
- Captum: https://github.com/pytorch/captum

- Automatic model routing is per-turn: `selected_model_id` is injected into tool calls before `ToolNode` execution. Tool implementations must resolve that ID and must not use `loader.get_active()` for automatic execution.

- Evaluation dependencies installed into the project `.venv` must keep `langgraph-sdk>=0.3,<0.4`; `langgraph 1.2.0` rejects SDK 0.4.x. Run `python -m pip check` after changing evaluation dependencies.
- AssistantUI's LangGraph message converter exposes per-message custom metadata from `AIMessage.additional_kwargs["metadata"]`; store UI-facing message metadata such as `llm_name` in that nested object rather than directly in `additional_kwargs`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `Hoangkim1301/xai_multimodel_conversation_explaination`; use the `gh` CLI (see Git Rules). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `GLOSSARY.md` and `docs/adr/`. See `docs/agents/domain.md`.

## Langfuse (local observability and evaluation)

- A local, pinned, localhost-only Langfuse stack lives in `langfuse/` (`compose.yaml`,
  `.env.example`, `README.md`). Generate its git-ignored `langfuse/.env` with
  `scripts/langfuse-init-env.ps1`; the script refuses to overwrite an existing file because the
  database volumes keep their old passwords. Telemetry is off and Langfuse Cloud is not used.
  ClickHouse's host ports are remapped in the compose file (9000→9100: corporate ZSATunnel
  owns host 9000; 8123→9101: the SIMXAI LangGraph Server port) — nothing in the stack uses
  the host side.
- Agent tracing is opt-in: `backend/src/agent/tracing.py` returns no handler unless
  `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` (or `LANGFUSE_BASE_URL`) are all
  set, and a missing `langfuse` package or a failing handler only logs a warning. `graph.py`
  exports `with_tracing(builder.compile())`; the result must stay a `CompiledStateGraph`
  (`tests/agent/test_tracing.py` pins this). The `langfuse` SDK (v5) needs Python 3.11 or newer
  (`langchain-core>=1` and `openai>=1.0`, both already backend deps) and is the `tracing` extra
  of `backend/pyproject.toml`.
- Import `langfuse` only in `agent/` and `api/` (and the evaluation package), never in `xai/` or
  `conv/`.
- Server-run tracing requires `langgraph-api` 0.10.0 (upgraded from the EOL 0.8.7; 0.10.0 is the
  newest release compatible with the `langgraph-sdk>=0.3,<0.4` pin — 0.14+ requires SDK ≥0.4.4
  and 0.13.x pins an OTel prometheus exporter that conflicts with langfuse). Keep `langgraph` at
  1.2.0 and `langgraph-sdk` at 0.3.x. On Windows, stop `langgraph dev` with
  `taskkill /PID <pid> /T /F`: `Stop-Process` leaves orphaned `multiprocessing.spawn` worker
  children that keep serving port 8123 with the old app.
- Spike results and the open questions they answered are in `langfuse/SPIKE-NOTES.md`. The design
  decisions are recorded in `docs/adr/0001`-`0005` and `langfuse_eval/judges/README.md` (the
  original design spec was a local, git-ignored file and no longer exists).
  Labels reach traces via run metadata (`langfuse_session_id` becomes the Langfuse Session;
  both `metadata=` and `config={"metadata": ...}` work); unlabeled runs get no session.
- The `langfuse_eval/` package (own `pyproject.toml`, Python 3.11+, editable-installed as
  `simxai-langfuse-eval`) holds the Langfuse dataset pipeline: `convert` (one-time conversion of
  the 92 old scenarios into the new dataset-item schema, lossless round-trip tested), `push`
  (validates everything, then idempotently upserts one dataset per suite `simxai/<suite>` with
  dataset-item ids = scenario ids, which must be unique across the whole Langfuse project), and
  the parity golden harness (`langfuse_eval/tests/golden/`, keyed by scenario id, per-run records
  keyed by `case_run_id`). See `langfuse_eval/AGENTS.md` for package conventions and the
  server quirks it works around (draft-07-compatible dataset schemas without `$schema`, no
  nested `additionalProperties`, no dataset-delete endpoint). Tests that import `simxai_eval`
  need `PYTHONPATH=evaluation/src`; the read-only rule for `evaluation/` applies to this package
  too. The aggregate suite manifests `nightly`/`release` are deliberately not converted.

- The official Langfuse CLI is `@langfuse/cli` (npm, generated from the OpenAPI spec,
  `npx @langfuse/cli api <resource> <action>`). There is no Python-SDK CLI; the Python venv
  only exposes our own `simxai-langfuse-eval`. The CLI authenticates via
  `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` (+ `LANGFUSE_HOST`) and works against the
  self-hosted server. Its bundled spec snapshot (4.71.0) trails the server (4.77.0), so the
  newest endpoints may be missing — fall back to the raw client in
  `langfuse_eval/langfuse_client.py` for those. Use the CLI for ad-hoc probing/debugging
  (e.g. the managed-evaluator catalog: `api evaluators`, `api evaluation-rules`); the
  programmatic pipeline stays on the langfuse SDK, and the CLI is not a package dependency.
  Verified on 4.77.0: `api health get` → `{"status": "OK", "version": "4.77.0"}`; both package
  names (`@langfuse/cli` and unscoped `langfuse-cli`) resolve; `--curl`/`--json` flags work.
  Evaluators and evaluation rules are fully creatable via API on self-hosted (`evaluators`
  `create` supports `llm_as_judge` with prompt/structured `outputDefinition`/`modelConfig` and
  `code` with `sourceCode`; spec lists PYTHON and TYPESCRIPT runtimes — the "TS-only locally"
  spike note is unverified for 4.77 and needs a live probe). `evaluation-rules create` uses
  filter + `sampling` + `evaluator-assignments` and selects experiment datasets via a
  `datasetId` filter; create calibration rules **inactive**. LLM-as-judge evaluators run
  server-side and need a project LLM connection (`llm-connections upsert`); the project's list
  starts empty, as do evaluators/evaluation-rules/score-configs — the "managed evaluator
  catalog" (Ragas-partnered templates etc.) is a Langfuse Cloud UI convenience, not a
  self-hosted catalog to discover. The installed Agent Skill
  (`~/.agents/skills/langfuse`, official `langfuse/skills` repo) has matching references:
  `judge-calibration.md` (5-phase: inactive rule → calibration dataset `judge-calibration/<judge-name>`
  → Experiments-SDK run with exact-match Boolean evaluator → ≥85% accuracy target → deploy with
  `production` label), `error-analysis.md`, `ci-cd.md` (`langfuse/experiment-action`).

## Langfuse Runner (Plan 3, langfuse_eval)

- The Langfuse runner stack lives in `langfuse_eval/` (`transcript.py`,
  `runner.py`, `evaluators.py`, `run.py`, `run_evaluators.py`, `parity.py`).
  It drives the real SSE path per dataset item (`simxai-langfuse-eval run`),
  builds the per-turn transcript from final thread state, computes the
  deterministic code scores, and starts k experiments (`{llm}__{date}__r{i}`,
  `max_concurrency=1`, pinned dataset versions). See `langfuse_eval/AGENTS.md`
  for package conventions and the parity mapping decisions.
- Parity is complete: the new scores reproduce the Plan 2 goldens at 100%
  agreement over 39 goldens × 270 recorded runs (2640 compared rows);
  `langfuse_eval/tests/parity-report/` holds the derived report artifacts.
- The live smoke test is opt-in (`SIMXAI_RUN_LIVE_SMOKE=1`) and derives its LLM
  config from `GET /setup/status`; it reuses `simxai/smoke` sliced to one item.
  A live verification still requires a configured, *chat-capable* LLM endpoint —
  endpoint reachability (`/models` 200) does not prove chat availability.
- Stop `langgraph dev` only with `taskkill /PID <pid> /T /F`; `Stop-Process`
  leaves orphaned `multiprocessing.spawn` workers serving stale port 8123.

## Langfuse Judges (Plan 4, langfuse_eval)

- The five LLM-as-a-judge evaluators are Langfuse-native (created via the
  public API, executed by the Langfuse worker through the `simxai-judge` LLM
  connection, model `glm-5.3-flash` until 2026-11-15, then `deepseek-v4.1-flash`; `glm-5.3-flash` is stopped); their prompt sources live in
  `langfuse_eval/judges/*.md` and the decisions/calibration record in
  `langfuse_eval/judges/README.md`. The 2026-11-12 calibration ran against
  human labels on `glm-5.3-flash` (zero false passes; groundedness re-approved provisionally with
  rubric r9 after a deep-dive adjudication — its live verification is pending
  the next live run). All five are attached to the live evaluation rule; the DeepSeek
  switch was calibrated with the user on `deepseek-v4-pro` (numbers not kept, see the judges README). The in-process judges (`run --inprocess-judge`)
  use `deepseek-v4-pro` with tool descriptions, call arguments and the model catalog as evidence (retrying gateway 529s), never the system
  prompt; see the 2026-11-17 section of the judges README.
- The judge score join is per experiment item: `experiment_item_id` equals the
  scenario id, and scores are fetched with `scores.get_many(trace_id=...)` —
  the embedded `list_items` scores exclude judge/trace-level scores on 4.77.0.
  Pass^k is computed per model in `report.py`; the `report` CLI command
  compares models side by side. Release gating is manual (CI gate skipped —
  the stack is not reachable from hosted runners).
- The gateway hostname `api.siemens.com` resolves into the corporate CGNAT
  range, so Langfuse's SSRF check needs
  `LANGFUSE_LLM_CONNECTION_WHITELISTED_HOST=api.siemens.com` in
  `langfuse/.env`. ANNOTATION-source score updates must carry a `configId`
  (the ingestion silently drops them otherwise) and CATEGORICAL values are
  strings even when the config's categories are numeric. See
  `langfuse_eval/AGENTS.md` for the full judge conventions.

## Agent Evaluation Harness

- The harness is a read-only observer of the normal app. Start the frontend, FastAPI, and LangGraph services with `scripts/start-system.ps1`, upload/select models and datasets in the app, then run `scripts/run-evaluation.ps1`.
- The runner connects to ports 8123/8001, reads the existing `/models` catalog by exact name, sends scenario prompts, attaches declared images, and records the external stream. It does not launch a second coding-agent evaluator. It never generates, uploads, replaces, or deletes models/datasets.
- Uploaded model UUIDs are normalized to scenario aliases in canonical `trace.jsonl` tool-call and tool-result events; the agent still chooses the model autonomously, and incorrect routing fails the case.
- Keep internal evaluation case-run directory names bounded because duplicated scenario IDs can exceed the Windows 260-character path limit.
- A live evaluation still needs a reachable configured LLM endpoint. Service health alone does not prove the graph can call the LLM; an unavailable default Ollama endpoint appears as streamed `ConnectError` events.
- The intended 10-function evaluation matrix represents what-if behavior with `get_prediction` on a modified instance; do not add a separate `explain_what_if` tool unless the product decision changes.
- Image evaluation cases use the existing `mnist_model_scripted` upload and deterministic MNIST-style digit-1/digit-9 attachments. The TinyCNN fixture is not part of the live evaluation suite.
- Canonical evaluation artifacts are version 2: each case keeps only `case.json` plus the complete observable `trace.jsonl`; run-level files are `evaluation.md`, reference-only `run-index.json`, and `score-summary.json`. Do not write `summary.json`.
- `simxai-eval report --run-id <id>` also writes `human-review.md` into the run folder (built by `simxai_eval/human_review.py` from `case.json` + `trace.jsonl` + the scenario YAML; failed cases first). It shows per case the question, required models, expected vs. actual tool calls, the generated answer and the verdict. It is a derived view, not a canonical artifact: never put it in `run-index.json`.
- Scenario files in `evaluation/scenarios/cases/` are named `NNN-<slug>.yaml` (number first) but the `id:` inside stays `<slug>-NNN`. Cases are resolved by `id` via `schema_io.find_scenario_path`, never by building `cases/{id}.yaml`. Case numbers are not unique (15 numbers are shared), so the slug is what makes a file name unique.
- `run-index.json` must contain only compact case metadata and relative `case.json` references. Never embed observations, traces, tool outputs, model catalogs, datasets, or LangGraph state/history.
- Raw LangGraph events/state-history are written only below `cases/.../raw/` when `simxai-eval run --debug` is explicitly requested. Hidden chain-of-thought is not captured or inferred.
- In scenario YAML inline mappings, quote `description` values that contain commas or other mapping punctuation; otherwise the YAML parser can interpret parts of the prose as extra fields.
- The evaluation runner enforces `budgets.max_tool_calls` after each observed turn. A breach stops subsequent turns, records a `budget_exceeded` case failure, and preserves the partial canonical trace.
- The opt-in agent-only LLM proof is `backend/tests/agent/test_agent_only_llm_poc.py`; it keeps the production graph, prompt, tool definitions, and configured LLM, while replacing only the tool executor and model catalog with test fixtures. It needs no uploaded model and is skipped unless `SIMXAI_RUN_AGENT_ONLY_LLM_POC=1` is set.

## Image Input Contract

- Image classifiers must declare `image_preprocessing` metadata with `[height, width]`, color mode, letterbox resize policy, padding value, and optional channel normalization. The upload route rejects image models without a reliable target size; known legacy bundles may use narrowly scoped metadata inference.
- Image tools return `preprocessing_applied` and image explanations may also include an original-coordinate overlay. Describe letterbox padding as padding, never as cropping.

## Model Upload Inspection

- `POST /upload/inspect` is a read-only metadata suggestion path. It may deserialize a trusted `.pkl`/`.pt` artifact into a temporary file, but must not call `loader.register()`, persist `registry.json`, or activate a model.
- Inspection fields carry source/confidence information. Keep uncertain descriptions, training notes, dataset names, feature types, class labels, and image preprocessing values empty instead of presenting guesses as facts.
- `/upload/inspect` still deserializes the artifact (`inspect_model → load_model`), so it is exactly as code-executing as `/upload`; gate or sandbox both together. See `docs/vps-multi-user-analysis.md` for the multi-user/auth analysis.
- LLM client construction lives in `agent/llm_factory.py` (`create_llm()`), used by `agent/nodes.py` and `api/routes/title.py`; any per-user/BYOK LLM change goes there.
- The frontend upload form keeps inspected values editable and gives CSV-derived feature/target metadata precedence over automatic suggestions. It must call the backend inspection endpoint rather than deserialize model files in the browser.

## Staging Deployment

- `deploy/compose.yaml` supports `BACKEND_IMAGE_REF` and `FRONTEND_IMAGE_REF` digest overrides. The CD workflow resolves the published SHA tag to registry digests before deploying; keep the tag fallback for manual/local image-only updates.
- Staging must override `COMPOSE_PROJECT_NAME`, `UPLOAD_VOLUME_NAME`, and `LANGGRAPH_VOLUME_NAME`, in addition to using different host ports. Fixed volume names otherwise make staging share production uploads or LangGraph chat state on the same Docker host.
- `scripts/staging-smoke.sh` checks direct and frontend-proxy health endpoints, service state, and the exact LLM model from inside the agent container. Health checks alone do not prove browser/SSE/XAI readiness; enable the canonical staging evaluator only after the staging model catalog and reachable proxy URLs are provisioned.
