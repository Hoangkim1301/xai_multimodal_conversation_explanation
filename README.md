<div align="center">

# 🧠 SIMXAI Conversational Agent

**Talk to your black-box model. Get grounded explanations back.**

An LLM-powered, multimodal Explainable AI (XAI) agent. Upload a classifier, ask questions in
plain language, and receive predictions, feature attributions, and counterfactuals for
**tabular**, **image**, and **text** models with interactive visualizations.

[![Container images](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/actions/workflows/container-images.yml/badge.svg)](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/actions/workflows/container-images.yml)
[![Quality & security](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/actions/workflows/quality-security.yml/badge.svg)](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/actions/workflows/quality-security.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Node](https://img.shields.io/badge/node-18%2B-339933?logo=node.js&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C?logo=langchain&logoColor=white)
![React](https://img.shields.io/badge/React_18-AssistantUI-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)

[Quickstart](#-quickstart) ·
[Features](#-features) ·
[Architecture](#-architecture) ·
[XAI tools](#-xai-tools) ·
[Deployment](#-docker-deployment) ·
[Evaluation](#-testing--evaluation)

</div>

---

## ✨ Why SIMXAI?

Traditional conversational XAI systems chain intent classifiers, slot fillers, and template
generators. **SIMXAI** replaces that pipeline with a **single tool-calling LLM** that bridges
users to established XAI methods (SHAP, LIME, Grad-CAM, DiCE), keeping answers **faithful** to
real explainer output rather than LLM guesswork.

*Illustrative exchange:*

```text
You:   Why did the model reject applicant #42?
Agent: → get_local_explanation(instance=42)
       The prediction was driven mainly by credit_history (-0.31) and duration (-0.18)…
       [interactive SHAP chart]
You:   What would need to change to get approved?
Agent: → explain_how_to_be_that(instance=42, target_label="approved")
```

## 🚀 Features

- 💬 **Natural-language XAI**: 10 core explanation tools plus an opt-in `get_llm_opinion` tool.
- 🖼️ **Multimodal**: tabular, image, and text classifiers.
- 📊 **Interactive visuals**: SHAP and LIME attributions rendered with Plotly.
- 🔥 **Image saliency**: Grad-CAM or occlusion sensitivity, projected back onto the original image.
- 🔄 **Counterfactuals**: DiCE for tabular data and text-specific counterfactuals.
- 🧭 **Multi-model routing**: the agent picks the right model from your catalog on every turn.
- 📚 **Model documentation search**: per-model `.md`/`.txt` docs searched on demand.
- ⚡ **Streaming UX**: token streaming and tool-progress indicators via LangGraph SSE + AssistantUI.
- 🔌 **Bring your own LLM**: any OpenAI-compatible endpoint (vLLM, LM Studio, hosted APIs, …).
- 🐳 **Production-ready packaging**: GHCR images, Docker Compose, Nginx proxy, staging pipeline.

## ⚡ Quickstart

### Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | 3.10+ | Backend and agent |
| Node.js | 18+ | Frontend (npm 9+) |
| LLM endpoint | — | An OpenAI-compatible API with tool calling (vLLM, LM Studio, hosted APIs) |

### 1. Install

```bash
git clone https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination.git
cd xai_multimodel_conversation_explaination

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e "backend/[dev,xai]"

npm --prefix frontend install
```

### 2. Configure the LLM

```powershell
Copy-Item .env.example .env
```

Edit `.env` (Git-ignored, so credentials stay local) and set at least:

```
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=
AGENT_MODEL=your-served-model-name
```

The start script reads its settings from `.env`; you do not pass flags. A variable already set
in your shell wins over `.env`.

### 3. Run

```powershell
.\scripts\start-system.ps1
```

What runs is decided by `.env`:

| Mode | `.env` | Result |
|------|--------|--------|
| XAI (default) | `CODING_ENABLED=false` | Plain-language prompt (`SYSTEM_PROMPT_LABEL`, default `production`). Slack gateway starts unless `SLACK_GATEWAY_ENABLED=false`. Document RAG is on when `RAG_ENABLED=true` and the other `RAG_*` settings are set. |
| Coding, for technical users | `CODING_ENABLED=true` and `SLACK_GATEWAY_ENABLED=false` | The same agent plus the bash coding tool, reading its own Langfuse prompt `simxai-system-prompt-coding` (unless `SYSTEM_PROMPT_NAME` names another). |

The coding tool is one `bash` tool. Set `CODING_WORKSPACE` in `.env` to an absolute folder
outside `UPLOAD_DIR`: each chat gets its own subfolder there, and commands start in it. On Windows it
needs Git for Windows (Git Bash). Without a workspace or a bash, the agent starts without the tool
and the log says why.

The coding tool runs commands on this machine, so use it only where you trust everyone who can
reach the app. If `CODING_ENABLED=true` while Slack is on, the script stops before starting
anything and tells you which variable to change. Push the coding prompt once (Langfuse must be
running, see `langfuse/README.md`):
`simxai-langfuse-eval prompt-push langfuse_eval/prompts/system-prompt-coding.md --name simxai-system-prompt-coding --label production`.
This creates a separate prompt; it does not touch `simxai-system-prompt`.

Then open **http://localhost:5173** and upload your first model. 🎉

| Service | URL | Purpose |
|---------|-----|---------|
| Frontend | http://localhost:5173 | Chat interface |
| LangGraph server | http://localhost:8123 | Threads and agent SSE runs |
| FastAPI backend | http://localhost:8001 | Uploads, health, models, titles |

### Fill classifier details from a model card

In **Models**, select the model file and then its Markdown model card (up to 1 MiB).
Review the fields marked **Model card**, make any edits, and select **Upload model**.
For example, an Iris classifier card can start with this YAML front matter.

```yaml
---
model_name: Iris species classifier
algorithm: Decision tree
description: Predicts the species from flower measurements.
training_notes: Trained with a maximum tree depth of 3.
dataset:
  name: Iris
  target_classes: [setosa, versicolor, virginica]
  feature_specs:
    - {name: sepal_length, dtype: float}
    - {name: sepal_width, dtype: float}
    - {name: petal_length, dtype: float}
    - {name: petal_width, dtype: float}
---
```

Plain Markdown cards can also use a title, headings such as `## Description`,
or labeled lines such as `**Dataset name:** Iris`. For API uploads, send the
card as the multipart `model_card` field to `POST /upload`. Values supplied
in the `metadata` JSON form field override the corresponding card fields.

## 🏗️ Architecture

```mermaid
flowchart TD
    UI["React + AssistantUI<br/>:5173"] -- "LangGraph SDK · SSE" --> LG["LangGraph agent server<br/>:8123"]
    UI -- "REST: uploads, models, titles" --> API["FastAPI backend<br/>:8001"]
    LG --> ALG["SIMXAI 6-step loop<br/>(conv/)"]
    ALG --> TOOLS["Auto-discovered XAI tools<br/>(agent/tools/)"]
    TOOLS --> XAI["Framework-pure XAI methods<br/>SHAP · LIME · Grad-CAM · DiCE"]
    LG <--> LLM[("OpenAI-compatible LLM")]
```

Every turn follows the SIMXAI loop:

| Step | What happens |
|------|--------------|
| 1. **Decide** | Does this request need an XAI tool? |
| 2. **Select** | Which function matches the user's intent? |
| 3. **Extract** | Pull arguments from the query and dialogue history. |
| 4. **Clarify** | Ask the user when arguments are still missing. |
| 5. **Execute** | Run the tool against the selected model. |
| 6. **Generate** | Answer in natural language, grounded in the tool output. |

The codebase enforces three independence boundaries: `xai/` and `conv/` have **zero** LangGraph,
LangChain, or FastAPI imports, and `agent/` never imports from `api/`.

<details>
<summary><b>📁 Project structure</b></summary>

```text
backend/
├── src/
│   ├── xai/       # Framework-independent XAI methods
│   ├── conv/      # SIMXAI algorithm (pure Python)
│   ├── agent/     # LangGraph graph and auto-discovered tool wrappers
│   ├── api/       # FastAPI application and routes
│   └── config/    # Environment settings and prompts
└── tests/

frontend/src/
├── components/    # Chat, upload, progress, and XAI result components
├── hooks/         # AssistantUI/LangGraph runtime integration
├── lib/           # LangGraph client configuration
└── services/      # Direct FastAPI requests

langfuse_eval/     # Benchmark scenarios, runner, evaluators and judges (Langfuse)
deploy/            # Image-only production Compose + env templates
scripts/           # Start, test, and evaluation helpers
langgraph.json     # LangGraph server entry point
```

</details>

## 🧰 XAI tools

| Function | Example request |
|----------|-----------------|
| `get_prediction` | "What does the model predict for this instance?" · *also handles what-if* |
| `get_local_explanation` | "Why did it make this prediction?" |
| `get_global_explanation` | "Which features matter overall?" |
| `explain_why_not` | "Why was class B not predicted?" |
| `explain_how_to_be_that` | "What would need to change to get class B?" |
| `explain_how_to_still_be_this` | "What can change without changing the prediction?" |
| `get_model_performance` | "How accurate is this model?" |
| `get_model_information` | "What kind of model is this?" |
| `get_data_information` | "What data was this trained on?" |
| `get_output_information` | "What do the output labels mean?" |
| `get_llm_opinion` *(opt-in)* | "What is your independent assessment of this instance?" |

> [!NOTE]
> What-if questions are answered by `get_prediction` on a modified instance; there is no
> separate `explain_what_if` tool. Image-facing tools require an explicit uploaded
> `instance_id`; there is no "latest image" fallback.

<details>
<summary><b>🖼️ Image model input contract</b></summary>

Image classifiers declare their input contract on upload: target `[height, width]`, color mode,
letterbox resize policy, padding value, and optional channel normalization. The backend keeps the
original image, resizes it without changing the aspect ratio, and pads it to the target size.
Results report the applied preprocessing, and saliency maps are projected back onto the original
image when possible. Uploads without a reliable target size are rejected; the system never assumes
a default such as 32×32.

</details>

## ⚙️ Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_MODEL` | `qwen-3.5-9b` | Model name, which must match what the LLM server serves |
| `LLM_PROVIDER` | `openai-compatible` | The only supported provider |
| `LLM_BASE_URL` | `http://localhost:8000/v1` | LLM API base URL |
| `LLM_API_KEY` | *(empty)* | API key for hosted endpoints |
| `UPLOAD_DIR` | `uploads/` | Shared model and instance storage |

## 🐳 Run with one Docker command

The standalone image runs the frontend, API and agent in one container. You don't need a `.env`
file: enter the LLM connection in the app after it starts.

> [!WARNING]
> **Trusted users only.** The app has no login. Anyone who can reach the port can use it and change
> the LLM connection. Run it on your own machine, or on a server that only trusted people can reach.

The image is private until the repository is published. Collaborators log in once with a GitHub
personal access token that has the `read:packages` scope:

```bash
echo <YOUR_TOKEN> | docker login ghcr.io -u <your-github-username> --password-stdin
```

Start the app:

```bash
docker run -d --name simxai --restart unless-stopped -p 8080:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v simxai-data:/data \
  ghcr.io/hoangkim1301/xai-multimodel-conversation-explaination-standalone:latest
```

Open <http://localhost:8080>. The first visit shows the **LLM setup** window. Fill in the fields
for your model server:

| Field | vLLM on the same machine | Hosted or remote server |
|-------|--------------------------|-------------------------|
| Provider | `openai-compatible` | `openai-compatible` |
| Base URL | `http://host.docker.internal:8000/v1` | the server's `/v1` address |
| API key | leave empty | your key |
| Model | the name from `--served-model-name` | the served model name |

Notes:

- **Inside the container, `localhost` means the container itself.** Use `host.docker.internal` to
  reach a server on the same machine. A remote server uses its own address.
- **Servers on the same machine must accept connections from Docker.** Start vLLM with
  `--host 0.0.0.0` if the container cannot reach them.
- The save only succeeds when the endpoint answers. Choose **Save anyway** to keep an endpoint that
  is currently unreachable.
- Change the connection later from the **LLM connection** dialog in the sidebar.
- Your uploads, chats and LLM settings live in the `simxai-data` volume. Keep it to keep your data.

Useful commands:

```bash
docker logs -f simxai                      # watch the logs
docker stop simxai && docker rm simxai     # stop and remove the container; the volume stays
docker pull ghcr.io/hoangkim1301/xai-multimodel-conversation-explaination-standalone:latest
```

To upgrade, pull the new image, remove the container, and run the start command again. The volume
is kept.

## 🐳 Docker deployment

The production deployment is **image-only**: the server needs no source checkout. Three
containers run from two GHCR images (`backend` and `agent` share the backend image). Uploads and
LangGraph state live in named volumes.

```bash
# /opt/simxai contains compose.yaml (from deploy/) and simxai.env (from simxai.env.example)
cd /opt/simxai
cp simxai.env.example simxai.env && chmod 600 simxai.env   # then set the LLM settings

docker login ghcr.io --username Hoangkim1301               # token with read:packages
docker compose --env-file simxai.env -f compose.yaml config --quiet
docker compose --env-file simxai.env -f compose.yaml pull
docker compose --env-file simxai.env -f compose.yaml up -d --no-build
```

To update, adjust `IMAGE_TAG` if needed and rerun `pull` + `up -d --no-build`. **Do not remove
the named volumes.**

> [!IMPORTANT]
> The stack is single-node and must run exactly **one** agent container. Horizontal scaling
> requires the PostgreSQL/Redis work tracked in
> [issue #81](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/issues/81).

📖 See [docs/deployment.md](docs/deployment.md) for LLM setup, rollback, backups, staging, and
hardening.

## 🧪 Testing & evaluation

```powershell
# Backend: run from backend/
cd backend; pytest

# Frontend
npm --prefix frontend run build

# Benchmark/evaluation package
cd langfuse_eval; python -m pytest tests -q
```

The [`langfuse_eval`](langfuse_eval/AGENTS.md) package is a **read-only black-box observer**: scenarios, deterministic scoring and
LLM judges. For a live run, start the three services, make sure the scenario models exist in the catalog, point to
a reachable LLM, and run `simxai-langfuse-eval run`. It never creates, replaces, or deletes models or datasets.

## 🩺 Troubleshooting

| Problem | Fix |
|---------|-----|
| `langgraph` not found | Activate `.venv` and install `backend/[dev,xai]` |
| LangGraph exits immediately | Run from the repository root; check that `langgraph.json` exists |
| Frontend cannot connect | Confirm LangGraph on `:8123` and FastAPI on `:8001` |
| Model never calls tools | Use a tool-calling model such as `llama3.1` |
| Streamed `ConnectError` events | The configured LLM endpoint is unreachable |
| `.pkl` upload fails | The artifact must load in the active Python env (legacy joblib `.pkl` is supported) |
| `ModuleNotFoundError: src` in tests | Run `pytest` from `backend/`, not the repository root |

## 🗺️ Roadmap

| Phase | Status |
|-------|--------|
| XAI method selection (SHAP, LIME, Grad-CAM, DiCE) | ✅ Done |
| 10 callable XAI functions with validation | ✅ Done |
| Web application (FastAPI + AssistantUI) | ✅ Done |
| Evaluation & testing harness | 🟡 Implemented, release-gated |
| Limited-user deployment (Docker, Nginx, GHCR) | 🟡 Implemented, not fully verified |
| Horizontal scaling (PostgreSQL/Redis) | ⏳ Planned ([#81](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/issues/81)) |

## 🔒 Security

> [!WARNING]
> Uploaded pickle files are **untrusted** and can execute arbitrary code when loaded. The API is
> currently unauthenticated. Keep the deployment inside a trusted, private network; public
> exposure requires authentication, isolation, and sandboxing.

- Never commit `.env` files, API keys, or model artifacts.
- Upload filenames are sanitized; keep upload storage outside public static directories.

## 🤝 Contributing

Contributions are welcome! Use `feat/…` or `fix/…` branches and
[Conventional Commits](https://www.conventionalcommits.org/). Before opening a PR, run the
backend tests, the frontend build, and Ruff (`ruff check --config backend/pyproject.toml`).
Contributor and coding-agent conventions are documented in [AGENTS.md](AGENTS.md).

## 📚 Acknowledgements

Built on the **SIMXAI** framework and the work of
[SHAP](https://github.com/slundberg/shap), [LIME](https://github.com/marcotcr/lime),
[Alibi](https://github.com/SeldonIO/alibi), [Captum](https://github.com/pytorch/captum),
[LangGraph](https://langchain-ai.github.io/langgraph/), and
[AssistantUI](https://www.assistant-ui.com/).

<div align="center">

⭐ If this project helps your research, consider giving it a star!

</div>
