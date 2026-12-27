# AGENTS.md — Multimodal Conversational XAI Agent

> Read scoped `AGENTS.md` files in `backend/`, `frontend/`, `langfuse_eval/` before working there.

## Library docs first

LangGraph, AssistantUI, `@assistant-ui/react-langgraph`, `@langchain/langgraph-sdk` and FastAPI change fast; training data predates their current APIs (CopilotKit patterns, pre-0.3 LangGraph, old AssistantUI). Before writing code that touches them, fetch the official docs and confirm every signature and import path:

- LangGraph https://langchain-ai.github.io/langgraph/ · AssistantUI https://www.assistant-ui.com/ · react-langgraph https://www.assistant-ui.com/docs/runtimes/langgraph
- langgraph-sdk https://www.npmjs.com/package/@langchain/langgraph-sdk · FastAPI https://fastapi.tiangolo.com/

Copy the pattern of an adjacent file first. Finish by running `pytest` (from `backend/`) or `npm run build`.

## Keeping docs current

After a task, record any new gotcha or corrected assumption where the next agent will look: root `AGENTS.md` for cross-subsystem rules, `backend/AGENTS.md`, `frontend/AGENTS.md`, or a `docs/agents/` reference doc. Skip anything findable from one file or command.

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
Tool result → SSE stream → AssistantUI toolkit tool cards (frontend/src/toolkit.js)
    |
User sees natural language response + interactive XAI visualization
```

Tool trace: `frontend/src/components/Chat/AssistantMessage.jsx` shows each tool call's arguments and result as JSON in a collapsed "Tool trace" under the call, and reasoning in a collapsed disclosure. The backend still emits custom `step` events, but the UI does not show them.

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
| LLM backend | OpenAI-compatible client (`langchain-openai`) |
| Backend API | FastAPI (port 8001) |
| Agent-UI Protocol | LangGraph SDK SSE (port 8123) |
| Frontend | React 18 + Vite 5 + Tailwind + AssistantUI |
| XAI libraries | SHAP, LIME, Alibi (DiCE), Captum |

**Ports**: LangGraph Server `8123`, FastAPI `8001`, Vite `5173`

**LLM config**: `LLM_PROVIDER` (`openai-compatible` only), `LLM_BASE_URL`, `LLM_API_KEY`, `AGENT_MODEL`

For local PowerShell startup, `scripts/start-system.ps1` loads those four settings
from the repo-root `.env` when they are not already set in the process environment.
Explicit script parameters take precedence. Do not configure local startup through
`start-system.local.ps1`; `.env.example` is the template.

One start script, `scripts/start-system.ps1`, no flags needed: settings come from `.env`. XAI mode
is the default. `CODING_ENABLED=true` is coding mode for technical users: it uses the Langfuse
prompt `simxai-system-prompt-coding` (a separate prompt, not a label of the XAI one; source
`langfuse_eval/prompts/system-prompt-coding.md`) unless `SYSTEM_PROMPT_NAME` is set, and the script exits before starting anything when the Slack gateway
is not disabled (`SLACK_GATEWAY_ENABLED=false`), because the coding tool runs commands on the host.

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

## Current State

**Fully functional demo** with 11 registered tools (see `backend/AGENTS.md` for backend notes, tests, and upload inspection).

Model file uploads accept `.pkl` and `.pt` only. Both are deserialized by code-executing loaders (see "Model Upload Inspection" in `backend/AGENTS.md`). The model catalog and API are unauthenticated; keep the deployment within the trusted private/limited-user boundary. Public multi-user exposure requires a separate authentication, ownership, and quota design.

### Reference docs (read before working in the area)

- `docs/agents/deployment.md` — Docker/compose, image-only server deploy, CI gates and Trivy, standalone image, staging, university GPU LLM config. Read before editing `deploy/`, `docker/`, `Dockerfile*`, `.github/workflows/`, or `scripts/ci/`.
- `docs/agents/genui.md` — generative UI (`render_spec` tool `GENUI_ENABLED`, the `generative-ui` skill, the catalog contract between `frontend/src/genui/catalog.js` and `backend/src/agent/tools/genui/catalog.json`, `SandboxFrame`, what is not built) and the skills system (`load_skill`, `SKILLS_*`). Read before editing `backend/src/agent/tools/genui/`, `backend/src/agent/skills/`, `frontend/src/genui/` or `frontend/scripts/export-genui-catalog.mjs`. After any catalog change run `npm run genui:export` in `frontend/` and commit both generated files.
- `docs/agents/langfuse-eval.md` — Langfuse stack, tracing, `langfuse_eval/` runner, judges, evaluation harness. Read before editing `langfuse/`, `langfuse_eval/`, `agent/tracing.py`, or running benchmarks.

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

SIMXAI source: https://anonymous.4open.science/r/SimXAI-CB30/ · SHAP, LIME, Alibi (DiCE), Captum on GitHub.

## Cross-cutting gotchas

- `data_pipeline/` is a standalone ELT demo (MySQL, dbt-duckdb, Airflow) with its own venv and compose project. It imports nothing from `backend/`; the agent only receives its model files by upload. Its pickle needs the same scikit-learn version as the backend. See `data_pipeline/README.md`.
- `slack_gateway/` is an optional Slack transport (`python -m slack_gateway`, see its README).
  `scripts/start-system.ps1` starts it unless `SLACK_GATEWAY_ENABLED=false` in `.env`;
  `deploy/compose.yaml` runs it as the `slack-gateway` service only with `COMPOSE_PROFILES=slack`
  (see `docs/agents/vm-deployment.md`). It talks to the LangGraph server through `langgraph-sdk` only and imports nothing from
  `backend/`. One Slack thread is one Session: the LangGraph thread id is a `uuid5` of team,
  channel and thread ts. It sends `context={"thread_id": ...}` like the web UI. Run its tests with
  `python -m pytest slack_gateway/tests` from the repo root (not from `backend/`).

- Subagents are an optional plugin (`src/subagents/`, `SUBAGENTS_ENABLED`, ADR 0015, `backend/AGENTS.md` "Subagents"). A subagent picks its tools by name from the registry at run time and must run in an empty `contextvars` context, or its tokens leak into the main stream.
- MCP client is an optional plugin (`src/mcp_client/`, `backend/AGENTS.md` "MCP client"). Off by default; `MCP_ENABLED=false` imports nothing. Tools named in `MCP_APPROVE` need Allow/Deny in the chat, which only works with `GUARD_TIER_MODE=local` (else they are refused). `start-system.ps1` refuses stdio servers with the Slack gateway on.
- Automatic model routing is per-turn: `selected_model_id` is injected into tool calls before `ToolNode` execution. Tool implementations must resolve that ID and must not use `loader.get_active()` for automatic execution.
- Document RAG is an optional plugin (`src/rag/`, `backend/AGENTS.md` "Document RAG"). Off by default; with `RAG_ENABLED=false` nothing imports `src.rag`. The embedder must produce 2000 dimensions or fewer (pgvector HNSW limit; `bge-m3` and `qwen3-embedding-0.6b` are 1024). The store is a sync SQLAlchemy Core engine (psycopg 3 driver), never an async engine: blockbuster, on under `langgraph dev`, rejects asyncpg's connect. The compose service `rag-postgres` runs only under `COMPOSE_PROFILES=rag`, `container-images.yml` publishes its image (`...-rag-postgres`) from `main`; `docker/compose.rag.yaml` runs it beside the standalone image for end users. `deploy/compose.yaml` gives the RAG settings to both `backend` (ingest, upload routes) and `agent` (search tool). With the store unreachable when the agent starts, the search tool is not registered until the agent restarts. The agent sees an ingest or delete within about 30 s. Details: `backend/AGENTS.md`, "Document RAG".
- Factory dashboard is an optional web-only plugin (`backend/src/factory/`, `FACTORY_ENABLED`). It reads only the Parquet files in `data_pipeline/data/export` (or `FACTORY_DATA_DIR`), needs `pip install -e "backend[factory]"`, and is not set up in Docker/compose yet. The files (plus `alerts.json` and `alert_outbox.json` from the RabbitMQ hand-off) are the contract with `data_pipeline/factory_pipeline/`; neither side imports the other.
- Memory is an optional plugin (`src/memory/`, `backend/AGENTS.md` "Memory", ADR 0014). Off by default; with `MEMORY_ENABLED=false` nothing imports `src.memory`. `MEMORY_DIR` must be absolute (compose: `/app/memories`, volume `simxai_memories`); `MEMORY_SCOPE=global` is shared by all chats and users.
- `langgraph-sdk` must satisfy `langgraph`'s cap (`langgraph 1.3.3` takes SDK 0.4.x; `langfuse_eval` and `slack_gateway` pin `>=0.4,<0.5`). Run `python -m pip check` after changing evaluation dependencies; the known leftovers are `streamlit` vs `pillow 13` and `instructor` vs `jiter 0.19`.
- `UPLOAD_DIR` must be one absolute path that the FastAPI process and the LangGraph server both use: FastAPI writes model and instance files, LangGraph reads them. Compose mounts `simxai_uploads` at `/app/uploads` for both. Document RAG keeps its uploads in FastAPI memory and does not use the directory.
- The UI shows each answer's model name (`LLM: ...`) from that message (`additional_kwargs.llm_model`, see `frontend/AGENTS.md`). Messages are not re-emitted after streaming: a second `updates` snapshot with the same id replaces the streamed content in AssistantUI and can replay the answer stream.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `Hoangkim1301/xai_multimodel_conversation_explaination`; use the `gh` CLI (see Git Rules). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-label vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one root `GLOSSARY.md` and `docs/adr/`. See `docs/agents/domain.md`.


