# Docker Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a repeatable CPU-only Docker Compose deployment for the frontend, FastAPI backend, and single-node LangGraph in-memory runtime, with persistent uploads/chat state, GHCR image versioning, and CI/CD preparation.

**Architecture:** Build the React frontend into a small Nginx image and run FastAPI and the LangGraph API module from a shared Python image with separate non-reloading commands. Compose mounts named volumes at `/app/uploads` and `/app/.langgraph_api`; the latter preserves the current LangGraph file-backed pickle state. The stack runs one agent container and is explicitly limited-user, single-node production; future PostgreSQL/Redis scaling is tracked in issue #81.

**Tech Stack:** Docker, Docker Compose, Python 3.10+, Uvicorn, LangGraph CLI/runtime, Node.js 20, Vite, Nginx, GitHub Actions, GitHub Container Registry.

## Global Constraints

- The external Ollama Cloud or university vLLM service is never containerized.
- Configure `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, and `AGENT_MODEL` through `.env`.
- Do not request GPU access from the initial application containers.
- Preserve uploaded models, datasets, registry metadata, and instances in `/app/uploads`.
- Preserve LangGraph file-backed thread/checkpoint data in `/app/.langgraph_api`.
- Run exactly one LangGraph agent container in the initial deployment.
- Use non-reloading deployment startup commands, not `scripts/start-system.ps1` or `langgraph dev` as the Compose command.
- Do not commit `.env`, API keys, model artifacts, or generated `.langgraph_api` state.
- Keep the deployment explicitly documented as single-node production for limited usage.
- Do not modify unrelated evaluation subsystem changes already present in the worktree.
- GHCR image tags must support immutable release versions or commit SHAs for rollback.
- CI/CD builds and pushes images but does not deploy to the university server.

---

## File Map

Create the following focused files:

- `Dockerfile.backend`: production Python runtime for FastAPI and LangGraph commands.
- `Dockerfile.frontend`: multi-stage Vite build and Nginx runtime.
- `docker-compose.yml`: services, volumes, networking, health checks, logs, and configurable images.
- `docker/nginx.conf`: production frontend routing and reverse proxy rules.
- `.dockerignore`: exclude local environments, caches, uploads, secrets, and generated state.
- `.env.example`: safe local and university configuration template.
- `docs/deployment.md`: server installation, LLM configuration, operations, rollback, and limitations.
- `.github/workflows/container-images.yml`: test, build, tag, and push workflow for GHCR.

Modify these existing files:

- `frontend/src/lib/langgraph.js`: make the LangGraph API URL configurable for the browser deployment while retaining local development fallback.
- `README.md`: link to deployment documentation and distinguish development from limited-user Docker deployment.
- `docs/superpowers/specs/2026-08-09-docker-deployment-design.md`: already approved; keep the implementation aligned with it.

Do not modify `backend/src/agent/graph.py` to add a checkpointer. The current LangGraph server owns the in-memory runtime and its file persistence.

---

### Task 1: Add production backend image

**Files:**
- Create: `Dockerfile.backend`
- Create: `.dockerignore`
- Modify: `backend/pyproject.toml` if a production-only dependency is required by the verified command; otherwise leave unchanged.

**Interfaces:**
- Produces image `simxai-backend:${IMAGE_TAG}`.
- Provides Python imports from `/app/backend/src`.
- Supports these runtime commands:
  - `python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8001`
  - `python -m langgraph_api.cli --host 0.0.0.0 --port 8123 --no-reload --config /app/langgraph.json --runtime-edition inmem`.

- [ ] **Step 1: Confirm the package installation path and direct API module available in the project dependency set.**

Run:

```powershell
.venv\Scripts\python.exe -m pip show langgraph-cli langgraph-api
```

Expected: `langgraph-cli[inmem]` provides `langgraph_api` and `langgraph_runtime_inmem`. The Docker image must install this extra explicitly; it must not depend on the developer's local virtual environment.

- [ ] **Step 2: Create the Docker build file with dependency caching and non-root execution.**

Use a Python 3.11 or 3.12 slim base compatible with the declared package floors. Copy `backend/pyproject.toml` first, install the project with the `xai` extra and runtime dependencies plus `langgraph-cli[inmem]`, then copy `backend/src` and `langgraph.json`. Create `/app/uploads` and `/app/.langgraph_api`, assign them to a non-root application user, set `WORKDIR /app`, and use exec-form commands only. The agent command must invoke `python -m langgraph_api.cli` with `--no-reload` and `--runtime-edition inmem`; this preserves file-backed persistence without using the development launcher.

- [ ] **Step 3: Exclude local state and secrets from the build context.**

Include `.venv/`, `node_modules/`, `frontend/dist/`, `uploads/`, `.langgraph_api/`, `.env`, test caches, Git metadata, and generated reports in `.dockerignore`.

- [ ] **Step 4: Build the backend image.**

Run:

```powershell
docker build -f Dockerfile.backend -t simxai-backend:test .
```

Expected: image builds without copying local uploads, `.langgraph_api`, or secrets.

- [ ] **Step 5: Smoke-test the FastAPI command in the image.**

Run the container with an isolated temporary uploads directory, map port `8001`, and request `/health`. Expected response: `{"status":"ok"}`.

- [ ] **Step 6: Commit the backend image changes.**

```bash
git add Dockerfile.backend .dockerignore backend/pyproject.toml
git commit -m "build: add production backend image"
```

---

### Task 2: Add production frontend image and proxy

**Files:**
- Create: `Dockerfile.frontend`
- Create: `docker/nginx.conf`
- Modify: `frontend/src/lib/langgraph.js`

**Interfaces:**
- Produces image `simxai-frontend:${IMAGE_TAG}`.
- Serves the compiled app on port `80` inside the container.
- Proxies `/api/` to `http://backend:8001/` and LangGraph SDK traffic to `http://agent:8123/`.
- Browser code obtains the LangGraph URL from a build-time `VITE_LANGGRAPH_API_URL` value, defaulting to `/langgraph` for the Compose deployment and retaining `http://localhost:8123` for direct local development when no value is supplied.

- [ ] **Step 1: Write the production URL behavior test or static verification target.**

Verify that the built frontend contains the configured relative LangGraph path and that local Vite development still uses the current direct localhost fallback. Use a focused source test if the frontend test stack exists; otherwise use `npm run build` plus a text search of the generated bundle.

- [ ] **Step 2: Update the LangGraph SDK client URL configuration.**

Change the hard-coded URL to:

```js
const LANGGRAPH_API_URL = import.meta.env.VITE_LANGGRAPH_API_URL || "http://localhost:8123";

export const client = new Client({ apiUrl: LANGGRAPH_API_URL });
```

Use `/langgraph` as the Compose build argument so the browser uses the same-origin Nginx proxy. Leave `frontend/vite.config.js` unchanged because its `/api` proxy is only used by the local Vite server and production routing belongs to Nginx.

- [ ] **Step 3: Add Nginx routing and a health endpoint.**

Configure Nginx to serve `/`, return `200` from `/healthz`, proxy `/api/` to FastAPI with the `/api` prefix removed, and proxy `/langgraph/` to the agent while preserving SSE headers, HTTP/1.1, buffering disabled, and long read timeouts.

- [ ] **Step 4: Build and inspect the frontend image.**

Run:

```powershell
docker build -f Dockerfile.frontend --build-arg VITE_LANGGRAPH_API_URL=/langgraph -t simxai-frontend:test .
```

Expected: Vite build succeeds and the Nginx image contains the compiled assets and proxy configuration.

- [ ] **Step 5: Commit the frontend image changes.**

```bash
git commit -m "build: add production frontend image"
```

---

### Task 3: Add Compose stack with persistent state

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`

**Interfaces:**
- Services: `frontend`, `backend`, and `agent`.
- Named volumes: `simxai_uploads` mounted at `/app/uploads` and `simxai_langgraph` mounted at `/app/.langgraph_api`.
- Default image references:
  - `${IMAGE_REGISTRY:-simxai}/${IMAGE_NAMESPACE:-xai-multimodel-conversation-explaination}-backend:${IMAGE_TAG:-local}`
  - `${IMAGE_REGISTRY:-simxai}/${IMAGE_NAMESPACE:-xai-multimodel-conversation-explaination}-frontend:${IMAGE_TAG:-local}`
- The Compose file must support local `build:` and registry `image:` operation without editing service definitions.

- [ ] **Step 1: Define safe environment defaults.**

Create `.env.example` with placeholders only:

```env
IMAGE_REGISTRY=ghcr.io/your-github-owner
IMAGE_NAMESPACE=xai-multimodel-conversation-explaination
IMAGE_TAG=latest
LLM_PROVIDER=ollama
LLM_BASE_URL=https://ollama.com
LLM_API_KEY=
AGENT_MODEL=your-ollama-cloud-model
CORS_ORIGINS=http://localhost:5173
```

Add a university vLLM example in comments using `LLM_PROVIDER=openai-compatible`, `http://vllm-host:8000/v1`, and the served model name.

- [ ] **Step 2: Define services and internal networking.**

Expose frontend port `${FRONTEND_PORT:-5173}:80`, FastAPI `${BACKEND_PORT:-8001}:8001`, and agent `${AGENT_PORT:-8123}:8123`, with those host ports configurable from `.env`. Pass the four LLM variables and `UPLOAD_DIR=/app/uploads` to both Python services. Set `LANGGRAPH_DISABLE_FILE_PERSISTENCE=false` explicitly for the agent so the installed in-memory runtime keeps file-backed persistence enabled.

- [ ] **Step 3: Add health checks.**

Use Python stdlib URL checks for the Python services so the backend image does not require curl. Check `http://localhost:8001/health` for FastAPI, `http://localhost:8123/ok` for LangGraph, and `http://localhost/healthz` for Nginx. Set start periods long enough for model/tool discovery and use retries without hiding a failed dependency.

- [ ] **Step 4: Add restart and bounded logging policies.**

Set `restart: unless-stopped` and Docker `json-file` options `max-size: 10m` and `max-file: 5` for each service.

- [ ] **Step 5: Add named volumes and single-agent boundary.**

Mount `simxai_uploads` into backend and agent. Mount `simxai_langgraph` into agent only. Set the agent `working_dir` to `/app` so the runtime's relative `.langgraph_api` path resolves inside the mounted volume. Do not define replicas or multiple agent services. Ensure `docker compose down` does not delete volumes and document that `docker compose down -v` destroys persisted state.

- [ ] **Step 6: Validate Compose interpolation.**

Run:

```powershell
Copy-Item .env.example .env
docker compose config
```

Expected: valid expanded YAML with no missing required values and no secrets printed from the repository.

- [ ] **Step 7: Commit the Compose configuration.**

```bash
git add docker-compose.yml .env.example
git commit -m "ops: add single-node Docker Compose deployment"
```

---

### Task 4: Add deployment operations documentation

**Files:**
- Create: `docs/deployment.md`
- Modify: `README.md`

**Interfaces:**
- Documentation must match the actual Compose service names, volume names, image names, ports, health endpoints, and commands.

- [ ] **Step 1: Document first installation on the university GPU server.**

Cover Docker Engine, Docker Compose plugin, Git checkout or deployment-file transfer, server firewall, persistent volume location, and the fact that application containers are CPU-only while the external LLM owns GPU inference.

- [ ] **Step 2: Document GHCR authentication.**

Explain creating a GitHub token with read-only package access, logging in with `docker login ghcr.io`, and keeping the token outside `.env` and source control.

- [ ] **Step 3: Document Ollama Cloud and university vLLM configuration.**

Include complete `.env` snippets for both providers and explain that `LLM_BASE_URL` must be reachable from the agent container. Do not assume `host.docker.internal` on Linux.

- [ ] **Step 4: Document lifecycle commands.**

Include:

```bash
docker compose up -d
docker compose down
docker compose ps
docker compose logs -f frontend
docker compose logs -f backend
docker compose logs -f agent
docker compose pull
docker compose up -d
```

State that updates must use `docker compose pull` followed by `docker compose up -d`.

- [ ] **Step 5: Document rollback and backups.**

Explain setting `IMAGE_TAG` to a known previous immutable tag, running `docker compose pull`, and recreating services. Provide volume backup commands for `simxai_uploads` and `simxai_langgraph`, and explicitly warn against `docker compose down -v`.

- [ ] **Step 6: Document the usage boundary and issue #81.**

State that this is single-node production for limited users, requires exactly one agent container, and is not safe for horizontal scaling because `.langgraph_api` is local pickle-backed state. Link issue #81 and describe the future PostgreSQL/Redis architecture.

- [ ] **Step 7: Add the deployment link to the root README.**

Keep local development instructions intact and add a concise Docker deployment section pointing to `docs/deployment.md`.

- [ ] **Step 8: Commit the documentation.**

```bash
git add docs/deployment.md README.md
git commit -m "docs: document Docker deployment operations"
```

---

### Task 5: Add GHCR CI/CD workflow

**Files:**
- Create: `.github/workflows/container-images.yml`

**Interfaces:**
- Trigger on pushes to the default branch, version tags matching `v*`, and pull requests for test/build validation.
- Publish only on trusted branch/tag pushes.
- Outputs backend and frontend images in GHCR with commit SHA and release tag metadata.

- [ ] **Step 1: Define workflow permissions and triggers.**

Grant `contents: read` and `packages: write` only at workflow/job scope needed for publishing. Pull requests run tests and image builds without pushing.

- [ ] **Step 2: Add backend test job.**

Set up the supported Python version, install `backend/[dev,xai]`, run tests from `backend/`, and do not require a live LLM endpoint. Preserve the repository’s `langgraph-sdk>=0.3,<0.4` evaluation constraint if dependency installation includes evaluation packages.

- [ ] **Step 3: Add frontend build job.**

Use Node 20, `npm ci`, and `npm run build` from `frontend/`.

- [ ] **Step 4: Add image build and push job.**

Use Docker Buildx and GHCR login with `${{ github.actor }}` and `${{ secrets.GITHUB_TOKEN }}`. Build `Dockerfile.backend` and `Dockerfile.frontend` with OCI source/revision labels. Push `sha-<commit>` for trusted builds and `vX.Y.Z` tags for release tags; optionally update `latest` only for the default branch.

- [ ] **Step 5: Verify workflow syntax and image naming.**

Run `npx --yes prettier@3 --check .github/workflows/container-images.yml`, inspect the workflow, and confirm no API key or `.env` contents are passed as build arguments.

- [ ] **Step 6: Commit the workflow.**

```bash
git add .github/workflows/container-images.yml
git commit -m "ci: publish versioned images to GHCR"
```

---

### Task 6: Verify the complete deployment

**Files:**
- Modify only files required to correct verified failures from Tasks 1-5.

- [ ] **Step 1: Run backend tests.**

Run from the backend directory:

```powershell
pytest
```

Expected: existing backend test suite passes without requiring a live LLM service.

- [ ] **Step 2: Build the frontend.**

Run:

```powershell
Set-Location frontend
npm ci
npm run build
```

Expected: production assets build successfully.

- [ ] **Step 3: Build and start the Compose stack locally.**

Run:

```powershell
Copy-Item .env.example .env
docker compose build
docker compose up -d
docker compose ps
```

Expected: frontend, backend, and agent become healthy; only one agent container exists.

- [ ] **Step 4: Smoke-test all public and internal health endpoints.**

Check the frontend `/healthz`, proxied `/api/health`, direct FastAPI `/health`, and direct agent `/ok` according to the configured port bindings. Expected: HTTP 200 responses.

- [ ] **Step 5: Verify proxy and SSE behavior.**

Open the frontend in a browser, create a thread, and send a test prompt against a reachable configured LLM. Confirm the response streams, uploads use `/api`, and the LangGraph client uses the same-origin proxy.

- [ ] **Step 6: Verify persistence across recreation.**

Upload a harmless test model/data fixture and create a chat thread. Run:

```powershell
docker compose up -d --force-recreate agent backend
```

Confirm uploaded data and the existing chat thread remain available. Do not run `docker compose down -v` during this test.

- [ ] **Step 7: Inspect logs and cleanup.**

Run:

```powershell
docker compose down
```

Expected: logs are service-separated and no unhandled startup errors remain; named volumes still exist.

- [ ] **Step 8: Review final changes and status.**

Run:

```powershell
git status --short
git diff --check
git diff HEAD~6..HEAD --stat
```

Confirm unrelated evaluation changes remain untouched and no secrets, model files, `.env`, or generated persistence files are staged.
