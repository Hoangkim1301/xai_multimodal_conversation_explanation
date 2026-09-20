# Multimodal Conversational XAI Agent

A research demo implementing the SIMXAI framework: an LLM-based conversational Explainable AI (XAI) agent. Upload one or more black-box models and interact with them through natural language to receive predictions, explanations, model information, and counterfactual suggestions across tabular, image, and text modalities.

## Architecture

```text
React + AssistantUI frontend                 :5173
        | LangGraph SDK / SSE
        v
LangGraph agent server                       :8123
        | orchestration and tool calling
        v
FastAPI backend                              :8001
        | uploads, model registry, metadata
        v
Framework-independent XAI methods
        SHAP - LIME - Grad-CAM - DiCE
```

The application uses a six-step conversational loop:

1. Decide whether an XAI tool is needed.
2. Select the function matching the user's intent.
3. Extract arguments from the current request and conversation history.
4. Ask for missing information when clarification is required.
5. Execute the selected tool.
6. Generate a natural-language response grounded in the tool result.

## Features

- Natural-language access to 10 XAI tools plus `get_llm_opinion` as an additional explicitly requested runtime tool (11 registered tools). What-if requests use `get_prediction` with a modified instance.
- Tabular, image, and text model support.
- SHAP and LIME feature explanations with interactive Plotly visualizations.
- Grad-CAM or occlusion-sensitivity image explanations.
- DiCE and text-specific counterfactual explanations.
- Multi-model catalog and model routing.
- Upload and activation of models, training data, and individual instances.
- Streaming responses and progress indicators through LangGraph and AssistantUI.
- Separate title-generation endpoint for persistent conversation titles.

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | Required by the backend |
| Node.js | 18+ | Required by the frontend |
| npm | 9+ | Bundled with Node.js |
| LLM endpoint | - | Ollama or an OpenAI-compatible API |

For local inference, install [Ollama](https://ollama.com) and pull a tool-calling model, for example:

```bash
ollama pull llama3.1
```

## Setup

### 1. Create the Python environment

From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e "backend/[dev,xai]"
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

### 2. Install frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

### 3. Configure the LLM

Copy the local configuration template:

```powershell
Copy-Item scripts\start-system.local.ps1.example scripts\start-system.local.ps1
```

Then edit `scripts/start-system.local.ps1` as needed:

```powershell
$ModelName   = "llama3.1"
$ApiKey      = ""
$LlmBaseUrl  = "http://localhost:11434"
$LlmProvider = "ollama"
```

The local configuration file is ignored by Git, so credentials are not committed.

## Run the application

From the repository root:

```powershell
.\scripts\start-system.ps1
```

The script starts each service in a separate terminal window:

| Service | URL | Purpose |
|---------|-----|---------|
| Frontend | http://localhost:5173 | Chat interface |
| LangGraph server | http://localhost:8123 | Threads and agent SSE runs |
| FastAPI backend | http://localhost:8001 | Uploads, health, models, and titles |

Open http://localhost:5173 in a browser.

## Docker deployment

The recommended server deployment is image-only: the server does not need to
clone this repository. It starts three containers but pulls only two images:
`backend` and `agent` share the backend image, while `frontend` uses the
frontend image. Uploaded models/data and LangGraph state are preserved in
named Docker volumes.

Obtain these two deployment artifacts from the approved release channel and
place them in `/opt/simxai`:

- `deploy/compose.yaml` as `/opt/simxai/compose.yaml`
- `deploy/simxai.env.example` as a template for `/opt/simxai/simxai.env`

Create the real server configuration and edit its LLM settings. Never commit
this file or its credentials:

```bash
cd /opt/simxai
cp simxai.env.example simxai.env
chmod 600 simxai.env
```

Authenticate Docker to GHCR once on the server. Use a GitHub token with
`read:packages`; enter it at the password prompt and do not put it in
`simxai.env`:

```bash
docker login ghcr.io --username Hoangkim1301
```

Validate, pull, and start the production stack:

```bash
docker compose --env-file simxai.env -f compose.yaml config --quiet
docker compose --env-file simxai.env -f compose.yaml pull
docker compose --env-file simxai.env -f compose.yaml up -d --no-build
docker compose --env-file simxai.env -f compose.yaml ps
```

For later updates, edit `IMAGE_TAG` if needed, then pull and recreate the
services. Do not remove the named volumes:

```bash
docker compose --env-file simxai.env -f compose.yaml pull
docker compose --env-file simxai.env -f compose.yaml up -d --no-build
```

See [docs/deployment.md](docs/deployment.md) for LLM configuration, start/stop
commands, updates, rollback, backups, and production hardening. Larger
deployments require the PostgreSQL/Redis scalability work tracked in [issue
#81](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/issues/81).

## Core XAI functions

| Function | Example request |
|----------|-----------------|
| `get_prediction` | "What does the model predict for this instance?" |
| `get_model_information` | "What kind of model is this?" |
| `get_data_information` | "What data was this trained on?" |
| `get_output_information` | "What do the output labels mean?" |
| `get_model_performance` | "How accurate is this model?" |
| `get_local_explanation` | "Why did it make this prediction?" |
| `get_global_explanation` | "Which features matter overall?" |
| `explain_why_not` | "Why was class B not predicted?" |
| `explain_how_to_be_that` | "What would need to change to get class B?" |
| `explain_how_to_still_be_this` | "What can change without changing the prediction?" |

## Additional runtime tool

| Function | Example request |
|----------|-----------------|
| `get_llm_opinion` | "What is your independent assessment of this instance?" |

Image-facing functions require an explicit uploaded `instance_id`; the application does not use a session-wide "latest image" fallback.

### Image model input sizes

Image classifiers declare their input contract when uploaded: target `[height, width]`, color mode,
letterbox resize policy, padding value, and optional channel normalization. The backend preserves the
uploaded image, resizes it without changing aspect ratio, and pads it to the model's target size.
Prediction and explanation results report the transformation, and image explanations are projected back
to the original image when possible. Image-model uploads without a reliable target size are rejected;
the system does not guess that every model expects 32×32.

## Project structure

```text
backend/
+-- src/
|   +-- xai/       # Framework-independent SHAP, LIME, Grad-CAM, DiCE methods
|   +-- conv/      # SIMXAI conversational algorithm and function specifications
|   +-- agent/     # LangGraph graph and manifest-driven tool wrappers
|   +-- api/       # FastAPI application and routes
|   +-- config/    # Environment settings and prompts
+-- tests/         # Backend tests

frontend/
+-- src/
|   +-- components/  # Chat, upload, progress, and XAI result components
|   +-- hooks/       # AssistantUI/LangGraph runtime integration
|   +-- lib/         # LangGraph client configuration
|   +-- services/    # Direct FastAPI requests

scripts/
+-- start-system.ps1
+-- start-system.local.ps1.example

langgraph.json       # LangGraph server entry-point configuration
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_MODEL` | `llama3.1` | Model name |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai-compatible` |
| `LLM_BASE_URL` | `http://localhost:11434` | LLM API base URL |
| `LLM_API_KEY` | _(empty)_ | API key for hosted endpoints |
| `UPLOAD_DIR` | repository `uploads/` | Shared model and instance storage |

## Tests

Backend tests expect `backend/` to be the working directory:

```powershell
.venv\Scripts\Activate.ps1
cd backend
pytest
```

Build the frontend with:

```powershell
cd frontend
npm run build
```

Run the evaluation harness from the repository root because its tests and
scenario paths are root-relative:

```powershell
.venv\Scripts\python.exe -m pytest evaluation/tests -q
.venv\Scripts\simxai-eval.exe validate --suite smoke
```

For a live evaluation, start the normal three-service application first, make
sure the exact scenario model names already exist in the application, and then
run `scripts/run-evaluation.ps1`. The evaluator is a read-only observer: it
does not create, replace, activate, or delete models or datasets.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `langgraph` is not found | Activate `.venv` and install `backend/[dev,xai]` |
| LangGraph exits immediately | Run from the repository root and verify `langgraph.json` exists |
| Frontend cannot connect | Confirm LangGraph is running on port 8123 and FastAPI on port 8001 |
| The model does not call tools | Use a tool-calling model such as `llama3.1` or a compatible hosted model |
| A `.pkl` upload fails | Ensure the artifact can be loaded by the active Python environment; legacy joblib-backed `.pkl` files are supported |

## Security

- Never commit `.env` files, API keys, or model artifacts.
- Uploaded pickle files are untrusted and can execute arbitrary Python code when loaded. Do not expose the upload service publicly without isolation or sandboxing.
- Upload filenames are sanitized by the backend; keep model and instance storage outside public static directories.

## Status

Phases 1-3 are implemented: XAI method integration, callable functions, and
the web application. Model routing, persistent per-chat image attachments,
dark mode, automatic multimodal fallback, and a limited-user Docker deployment
are also implemented.

The canonical evaluation harness is implemented on the
`feat/agent-evaluation` branch. It includes 20 scenarios, deterministic
scoring, complete observable conversation traces, and optional semantic
evaluation. Before release, reconcile that branch with the newer deployment
work on `main`; do not merge a branch that removes the canonical `evaluation/`
directory.

Current product decisions and release requirements:

- What-if behavior is intentionally represented by `get_prediction` with a
  modified instance; there is no separate `explain_what_if` tool.
- A live release evaluation still requires the normal services, the exact
  scenario model catalog, and a reachable configured LLM endpoint.
- The Docker deployment is limited to one node and one agent container. It is
  not horizontally scalable until the PostgreSQL/Redis architecture tracked in
  issue #81 is implemented.
