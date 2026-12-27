<div align="center">

# SIMXAI Conversational Agent

**Ask a black-box classifier why, in plain language.**

Upload a tabular, image or text model. A tool-calling LLM picks the right explanation method,
runs it, and answers from its output.

[![Quality & security](https://github.com/Hoangkim1301/xai_multimodal_conversation_explanation/actions/workflows/quality-security.yml/badge.svg)](https://github.com/Hoangkim1301/xai_multimodal_conversation_explanation/actions/workflows/quality-security.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

[Features](#features) ·
[Quickstart](#quickstart) ·
[Architecture](#architecture) ·
[XAI tools](#xai-tools) ·
[Deployment](#deployment)

<img src="docs/assets/demo.gif" alt="Demo: upload a scikit-learn model and ask about it, then a text model with LIME word highlights and an image model with a Grad-CAM heatmap" width="860">

<sub>A tabular model explained with SHAP, a text model with LIME and an image model with Grad-CAM, all in one chat.</sub>

</div>

## Data Engineering use case

[`data_pipeline/`](data_pipeline/README.md) is an ELT pipeline for a simulated factory: MySQL to a
Parquet lake, dbt star schema with tests, daily Airflow run, failure prediction and a dashboard.
The agent then explains why a machine is flagged.

## Why

Explanation libraries answer precise questions, but only for people who know which method to call
and how to read its output. Conversational XAI systems close that gap, often with a pipeline of
intent classifiers, slot fillers and answer templates. Following the SIMXAI framework, this
project replaces the pipeline with a single tool-calling LLM: the model decides what to explain,
established XAI methods compute it, and the answer is grounded in their results.

It is a research project developed at Marburg University.

## Features

- **Three modalities:** tabular, image and text classifiers.
- **10 explanation tools:** predictions, local and global attributions, contrastive and
  counterfactual questions, performance and dataset facts.
- **Visual answers:** feature-importance charts, highlighted text and saliency maps (Grad-CAM or
  occlusion) in the chat.
- **Counterfactuals:** DiCE for tabular data, dedicated methods for text and images.
- **Multi-model routing:** the agent chooses a model from your catalog on every turn.
- **Guarded tool calls:** each call is validated in code, and the agent asks when information is
  missing.
- **Bring your own LLM:** any OpenAI-compatible endpoint with tool calling (vLLM or a hosted API).

### Optional plugins

All are configured in `.env`; see [`.env.example`](.env.example).

| Plugin | What it adds | Switch |
|--------|--------------|--------|
| Document RAG | Answers from uploaded documents (PostgreSQL and pgvector) | `RAG_ENABLED` |
| Generative UI | Answers as interfaces built from the app's components | `GENUI_ENABLED` |
| Coding mode | A shell tool for technical users; runs commands on the host | `CODING_ENABLED` |
| [Slack gateway](slack_gateway/README.md) | Use the agent from Slack threads | `SLACK_GATEWAY_ENABLED` |
| Guard layers | Prompt-injection defences, with an [ablation study](promptfoo/README.md) | `GUARD_LAYERS` |

Tracing and evaluation use [Langfuse](langfuse/README.md) and the harness in
[`langfuse_eval/`](langfuse_eval/).

## Quickstart

### Run with Docker

The published image holds the web app, the API and the agent server. You need Docker and an
OpenAI-compatible LLM endpoint with tool calling. No clone and no `.env` file.

```bash
docker run -d --name simxai -p 127.0.0.1:8080:8080 --add-host=host.docker.internal:host-gateway -v simxai-data:/data ghcr.io/hoangkim1301/xai-multimodel-conversation-explaination-standalone:latest
```

Open <http://localhost:8080>, enter your LLM server address (and API key, if it needs one) and
choose a model. For an LLM server on the same machine, use `host.docker.internal` instead of
`localhost`. Uploads, chats and settings are kept in the `simxai-data` volume. The download is
large (several GB).

**With document search (RAG), optional.** Download
[`docker/compose.rag.yaml`](docker/compose.rag.yaml), remove the container above if you started it
(`docker rm -f simxai`; its data stays), then run:

```bash
docker compose -f compose.rag.yaml up -d
```

This adds a Postgres store and a **Documents** tab. Switch document search off and on in
**Settings > Features**. There you also choose the embedding model: on your LLM server (default
`bge-m3`), on another server, or none. It must give 1024 dimensions. Without one, documents are
searched by keyword only. Delete the documents before changing to a different embedding model.

**MCP servers, optional.** In **Settings > Connections**, add a server by its URL and switch MCP
servers on. For a server on the same machine, use `host.docker.internal` instead of `localhost`.

To try it without a model of your own, click **Load sample models**: it adds a Palmer penguins
classifier and a BANKING77 text classifier. The agent still needs your LLM connection to answer.

### Run from source

**Prerequisites:** Python 3.10+, Node.js 20+, and an OpenAI-compatible LLM endpoint with tool
calling.

#### 1. Install

```bash
git clone https://github.com/Hoangkim1301/xai_multimodal_conversation_explanation.git
cd xai_multimodal_conversation_explanation

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e "backend/[dev,xai]" "langgraph-cli[inmem]==0.5.1"
python -m spacy download en_core_web_sm    # used by text counterfactuals

npm --prefix frontend install
```

#### 2. Configure

```bash
cp .env.example .env
```

Set the LLM connection in `.env`, and turn the Slack gateway off unless you have Slack tokens:

```ini
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=
AGENT_MODEL=your-served-model-name
SLACK_GATEWAY_ENABLED=false
```

`.env` is Git-ignored.

#### 3. Run

**Windows (PowerShell):**

```powershell
.\scripts\start-system.ps1
```

**Linux / macOS**, one terminal per service, from the repository root with `.venv` active. In the
first two, export the `LLM_*` and `AGENT_MODEL` values above and a shared upload folder:

```bash
export LLM_PROVIDER=openai-compatible LLM_BASE_URL=http://localhost:8000/v1
export LLM_API_KEY= AGENT_MODEL=your-served-model-name
export UPLOAD_DIR="$PWD/uploads"
```

```bash
langgraph dev --no-browser --port 8123                  # terminal 1: agent server
cd backend && python -m uvicorn src.api.app:app --port 8001   # terminal 2: API
npm --prefix frontend run dev                           # terminal 3: web app
```

Open <http://localhost:5173> and upload a model.

> [!TIP]
> No model at hand? [`benchmark_models/`](benchmark_models/) has training scripts for tabular,
> image and text classifiers.

### Model cards

In **Models**, you can select a Markdown model card (up to 1 MiB) next to the model file to fill
in the classifier details. Review the fields marked **Model card** before you upload.

<details>
<summary><b>Example model card</b></summary>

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

Plain Markdown cards with a title, headings such as `## Description` or lines such as
`**Dataset name:** Iris` work too. API uploads send the card as the multipart `model_card` field of
`POST /upload`.

</details>

## Architecture

```mermaid
flowchart TD
    UI["React + AssistantUI<br/>:5173"] -- "LangGraph SDK · SSE" --> LG["LangGraph agent server<br/>:8123"]
    UI -- "REST: uploads, models, titles" --> API["FastAPI backend<br/>:8001"]
    LG --> ALG["SIMXAI 6-step loop<br/>(conv/)"]
    ALG --> TOOLS["Auto-discovered XAI tools<br/>(agent/tools/)"]
    TOOLS --> XAI["Framework-independent XAI methods<br/>SHAP · LIME · Grad-CAM · DiCE"]
    LG <--> LLM[("OpenAI-compatible LLM")]
```

Every turn follows the SIMXAI loop: **decide** whether a tool is needed, **select** it,
**extract** its arguments from the conversation, **clarify** with the user if something is
missing, **execute** it, and **generate** an answer from the result.

The layers are kept independent: `xai/` and `conv/` import no LangGraph, LangChain or FastAPI,
and `agent/` never imports from `api/`.

**Stack:** Python, LangGraph, FastAPI, React 18, Vite, Tailwind CSS, AssistantUI, SHAP, LIME,
DiCE and PyTorch.

<details>
<summary><b>Project structure</b></summary>

```text
backend/          Agent, API and XAI methods (src/) with tests
frontend/         React web app
slack_gateway/    Optional Slack transport
langfuse/         Self-hosted Langfuse stack for tracing
langfuse_eval/    Evaluation harness and judges
promptfoo/        Red-team and guard-layer experiments
benchmark_models/ Training scripts and data for test classifiers
deploy/, docker/  Compose files and container configuration
docs/             Architecture decisions and deployment guides
```

</details>

## XAI tools

| Function | Example question |
|----------|------------------|
| `get_prediction` | "What does the model predict for this instance?" (also what-if questions) |
| `get_local_explanation` | "Why did it make this prediction?" |
| `get_global_explanation` | "Which features matter overall?" |
| `explain_why_not` | "Why was class B not predicted?" |
| `explain_how_to_be_that` | "What would need to change to get class B?" |
| `explain_how_to_still_be_this` | "What can change without changing the prediction?" |
| `get_model_performance` | "How accurate is this model?" |
| `get_model_information` | "What kind of model is this?" |
| `get_data_information` | "What data was this trained on?" |
| `get_output_information` | "What do the output labels mean?" |

An opt-in `get_llm_opinion` tool adds the LLM's own assessment of an instance.

<details>
<summary><b>Image model input contract</b></summary>

Image classifiers declare their input contract on upload: target `[height, width]`, color mode,
letterbox resize policy, padding value and optional channel normalization. The backend keeps the
original image, resizes it without changing the aspect ratio and pads it to the target size.
Saliency maps are projected back onto the original image when possible. Uploads without a
reliable target size are rejected.

</details>

## Deployment

**Single container:** see [Run with Docker](#run-with-docker). To build the image yourself:

```bash
docker build -f Dockerfile.standalone -t simxai .
```

Open <http://localhost:8080> and enter the LLM connection in the setup window. For an LLM server
on the same machine, use `host.docker.internal` instead of `localhost`. Uploads, chats and
settings are kept in the `simxai-data` volume.

The image answers only to `localhost` by default. To open it by another name or IP address, add
`-e SIMXAI_ALLOWED_HOSTS=my-server.example` (comma-separated; no port). This is not a login.

**Docker Compose** for a server: see [docs/deployment.md](docs/deployment.md) for setup,
rollback, backups and hardening. The stack is single-node and runs exactly one agent container.

## Testing

```bash
(cd backend && pytest)              # backend tests
npm --prefix frontend test          # frontend tests
npm --prefix frontend run build     # production build
```

## Security

> [!WARNING]
> This is a research demo for trusted users. Uploaded model files are **untrusted code**:
> loading a pickle can execute anything. The app has no authentication. Do not expose it to the
> public internet.

## Contributing

Use `feat/…` or `fix/…` branches and
[Conventional Commits](https://www.conventionalcommits.org/). Before opening a pull request, run
the tests, the frontend build and `ruff check --config backend/pyproject.toml`.

## Contributors

[Kim Long Hoang](https://github.com/Hoangkim1301),
[Akshay Krishna N A](https://github.com/akshay-krishna-na), HNSchmiede and Bach.

## Acknowledgements

Built on the SIMXAI framework and on [SHAP](https://github.com/slundberg/shap),
[LIME](https://github.com/marcotcr/lime), [DiCE](https://github.com/interpretml/DiCE),
[Captum](https://github.com/pytorch/captum),
[LangGraph](https://langchain-ai.github.io/langgraph/) and
[AssistantUI](https://www.assistant-ui.com/).

## License

[MIT](LICENSE)
