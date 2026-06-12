# Multimodal Conversational XAI Agent

A research demo implementing the **SIMXAI framework** — an LLM-based conversational Explainable AI (XAI) agent. Upload a black-box classifier (`.pkl`) and interact with it through natural language to get explanations using SHAP, LIME, Grad-CAM, and counterfactuals.

---

## Architecture Overview

```
Frontend (React + AssistantUI)     port 5173
    │   LangGraph SDK / SSE
    ▼
LangGraph Server                   port 8123   ← agent SSE channel (/threads, /runs/stream)
    │
    ▼
FastAPI Backend                    port 8000   ← upload, health, eval (/upload, /health, /explain)
```

---

## Prerequisites

| Tool | Version | Notes |
|------|---------|-------|
| Python | ≥ 3.10 | Required for `.pkl` compatibility |
| Node.js | ≥ 18 | For the React frontend |
| npm | ≥ 9 | Bundled with Node.js |
| LLM endpoint | — | Ollama (local) **or** any OpenAI-compatible API |

> **Ollama users**: install from [ollama.com](https://ollama.com) and pull a tool-calling model. 
> **Recommended Models**: 
> - `gemma4:31b`
> - `qwen3.6:27b`
> - `gpt-oss:120b`



---

## Setup

### 1. Clone the repository

```bash
git clone <repo-url>
cd xai_multimodel_conversation_explaination
```

### 2. Python virtual environment

```powershell
# Create the venv at repo root (the start script expects .venv here)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install backend dependencies
pip install -e "backend/[dev,xai]"
```

> On Linux/macOS replace `Activate.ps1` with `source .venv/bin/activate`.

### 3. Frontend dependencies

```powershell
cd frontend
npm install
cd ..
```

### 4. Configure your LLM

Copy the example config and fill in your values:

```powershell
Copy-Item scripts\start-system.local.ps1.example scripts\start-system.local.ps1
```

Then edit `scripts/start-system.local.ps1`:

```powershell
# Example — OpenAI-compatible endpoint
$ModelName   = "gpt-5.4"
$ApiKey      = "YOUR_API_KEY"
$LlmBaseUrl  = "https://api.openai.com/v1"
$LlmProvider = "openai-compatible"

# Example — local Ollama
# $ModelName   = "llama3.1"
# $LlmBaseUrl  = "http://localhost:11434"
# $LlmProvider = "ollama"
```

> `start-system.local.ps1` is in `.gitignore` — your credentials will never be committed.

---

## Running the System

```powershell
# From repo root — starts all 3 services in separate terminal windows
.\scripts\start-system.ps1
```

| Service | URL | Purpose |
|---------|-----|---------|
| Frontend | http://localhost:5173 | Chat UI |
| LangGraph Server | http://localhost:8123 | Agent SSE stream |
| FastAPI | http://localhost:8001 | Upload, health, eval |

Open **http://localhost:5173** in your browser to start chatting.

---

## Project Structure

```
backend/
├── src/
│   ├── xai/                    # Pure-Python XAI methods (SHAP, LIME, Grad-CAM, DiCE)
│   ├── conv/                   # SIMXAI Algorithm 1 — 6-step conversational loop
│   ├── agent/                  # LangGraph orchestration (graph, nodes, state)
│   │   └── tools/              # 11 XAI tool wrappers
│   ├── models/                 # Classifier loader & metadata
│   ├── api/                    # FastAPI app, routes, Pydantic schemas
│   └── config/                 # Settings (env vars), system prompts
│
frontend/
├── src/
│   ├── components/              # Chat UI + per-tool XAI visualisation components
│   │   ├── Explanation/         # Generative UI components for XAI tools
│   │   ├── Upload/              # Model/Metadata upload forms
│   │   └── Layout/             # Shared UI structure
│   ├── hooks/                  # useLangGraphRuntime (bridges AssistantUI → LangGraph SDK)
│   ├── lib/                    # LangGraph SDK client config
│   └── services/               # Direct API calls (upload, health)
│
scripts/
│   ├── start-system.ps1              # Starts all 3 services
│   ├── start-system.local.ps1.example  # Copy → .local.ps1, add your credentials
│   └── test-backend.ps1              # Run backend pytest suites quickly
│
langgraph.json   # LangGraph Server config (graph entry point)
```

---

## 11 Core XAI Functions

The agent exposes these capabilities through natural language:

| # | Function | Example question |
|---|----------|-----------------|
| 1 | `get_prediction` | "What does the model predict for this patient?" |
| 2 | `get_global_explanation` | "How does the model work overall?" |
| 3 | `get_local_explanation` | "Why did it predict class A for this case?" |
| 4 | `explain_why_not` | "Why didn't it predict class B?" |
| 5 | `explain_how_to_be_that` | "What would need to change to get prediction B?" |
| 6 | `explain_how_to_still_be_this` | "What can change without flipping the prediction?" |
| 7 | `explain_what_if` | "What if feature X were higher?" |
| 8 | `get_model_performance` | "How accurate is this model?" |
| 9 | `get_data_information` | "What data was this trained on?" |
| 10 | `get_model_information` | "What kind of model is this?" |
| 11 | `get_output_information` | "What do the output labels mean?" |

---

## Environment Variables

These are set automatically by `start-system.ps1` / `start-system.local.ps1`. You can also export them manually:

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_MODEL` | `llama3.1` | Model name (provider-prefix format for LiteLLM, e.g. `ollama/llama3.1`, `gpt-4o-mini`) |
| `LLM_PROVIDER` | `ollama` | `ollama` or `openai-compatible` (Note: LiteLLM is used in newer versions) |
| `LLM_BASE_URL` | `http://localhost:11434` | LLM API base URL |
| `LLM_API_KEY` | _(none)_ | API key — required for hosted endpoints |

---

## Running Tests

```powershell
# Activate venv (from repo root)
.venv\Scripts\Activate.ps1

# Run all backend tests
python -m pytest -q backend/tests

# Run only API tests
python -m pytest -q backend/tests/api

# Run one specific test file
python -m pytest -q backend/tests/agent/tools/test_prediction.py

# Run tests that match a keyword/expression
python -m pytest -q backend/tests -k prediction
```

You can also use the helper script:

```powershell
# Run full backend suite
.\scripts\test-backend.ps1

# Run suite by area
.\scripts\test-backend.ps1 -Suite api
.\scripts\test-backend.ps1 -Suite agent
.\scripts\test-backend.ps1 -Suite models

# Run one file and optionally filter tests
.\scripts\test-backend.ps1 -Suite file -TestFile tests/agent/tools/test_prediction.py
.\scripts\test-backend.ps1 -Suite file -TestFile tests/agent/tools/test_prediction.py -Filter returns_correct_type
```

### Interpreting Test Output Quickly

- `30 passed` — all selected tests succeeded.
- `1 passed, 4 deselected` — your `-k` filter selected one test and excluded four others. This is expected for focused runs.
- `2 skipped` — tests were intentionally skipped (often platform-dependent or missing optional dependencies).
- `1 failed` — at least one assertion failed. Re-run with more detail:

```powershell
python -m pytest backend/tests -vv -x
```

- `warnings summary` — warnings do not fail the run by default, but they can reveal data/model mismatches. For stricter CI checks, treat warnings as errors:

```powershell
python -m pytest backend/tests -W error
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `langgraph: command not found` | Install backend deps: `pip install -e "backend/[dev,xai]"` |
| LangGraph Server exits immediately | Check `langgraph.json` is at repo root; verify `.venv` is activated |
| Frontend shows "connection refused" | Ensure LangGraph Server is running on port 8123 |
| Model doesn't call tools | Use a tool-calling model (e.g., `llama3.1`, `gpt-4o-mini`) |
| `.pkl` upload fails | Python version of the `.pkl` must match the running Python (3.10+) |

---

## Security Notes

- **Never commit** `.env`, API keys, or `.pkl` model files — all are in `.gitignore`
- User-uploaded `.pkl` files are inherently untrusted (Python pickle can execute arbitrary code) — do not run in production without a sandboxed environment
- Sanitize upload filenames to prevent path traversal attacks
