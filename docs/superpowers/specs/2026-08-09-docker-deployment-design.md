# Docker Deployment Design

## Goal

Provide a repeatable Docker Compose deployment for the SIMXAI application on a
university GPU server. The application containers are CPU-only. The server's
existing GPU-hosted LLM remains outside Docker and is reached over HTTP. This
initial deployment is explicitly single-node production for limited usage.

## Assumptions

- Local laptop usage may use Ollama Cloud through `LLM_PROVIDER=ollama`.
- University deployment will use an externally hosted vLLM or other
  OpenAI-compatible service through `LLM_PROVIDER=openai-compatible`.
- The external LLM owns GPU inference; Docker does not start or reserve GPUs.
- Uploaded models, datasets, registry metadata, and instances must survive
  image updates and container recreation.
- GitHub Container Registry (GHCR) is the intended future image registry for
  this private repository.
- CI/CD will build and publish images but will not automatically deploy to the
  university server.
- The current LangGraph development runtime's file-backed persistence is
  acceptable for the initial limited-user deployment.

## Architecture

Docker Compose runs three services:

1. `frontend` builds the React application in a Node stage and serves the
   production assets from Nginx. Nginx provides one browser-facing origin and
   proxies API requests to the internal services.
2. `backend` uses a shared Python image and runs FastAPI with a production
   Uvicorn command on port 8001.
3. `agent` uses the same Python image and runs the LangGraph server with the
   repository's `langgraph.json` configuration on port 8123.

The Python image is shared between `backend` and `agent` to avoid dependency
drift. Their commands and health checks remain independent. The frontend image
is separate because it contains only the compiled static application and Nginx.

The backend and agent share a named `simxai_uploads` volume mounted at
`/app/uploads`. `UPLOAD_DIR` is set to this absolute path in both containers.
The agent also receives a named `simxai_langgraph` volume mounted at
`/app/.langgraph_api`. This preserves the current LangGraph in-memory runtime's
pickle-backed thread/checkpoint files across agent container replacement. Both
volumes are not part of image replacement and must be backed up separately.

This persistence design requires exactly one agent container. It is not safe to
scale the agent horizontally while sharing local pickle files. See GitHub issue
[#81](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/issues/81)
for the future PostgreSQL/Redis scalability work.

## Configuration

Compose reads a root `.env` file, which is created from `.env.example` and is
not committed. It includes:

```env
IMAGE_REGISTRY=ghcr.io/your-github-owner
IMAGE_TAG=latest
LLM_PROVIDER=ollama
LLM_BASE_URL=https://ollama.com
LLM_API_KEY=
AGENT_MODEL=your-model
```

The university example changes only the LLM settings:

```env
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://vllm-host:8000/v1
LLM_API_KEY=
AGENT_MODEL=the-served-vllm-model-name
```

The LLM hostname must be reachable from the Docker network. The configuration
must not assume `host.docker.internal` on Linux. Secrets belong in `.env` or a
future secret manager, never in an image, Compose file, or GitHub workflow.

## Images and Releases

The initial Compose setup supports local builds. The CI/CD-ready image names
are:

- `${IMAGE_REGISTRY}/simxai-backend:${IMAGE_TAG}`
- `${IMAGE_REGISTRY}/simxai-frontend:${IMAGE_TAG}`

Tags should be immutable release versions or commit SHAs. `latest` is useful
for initial testing but is not the preferred production rollback target. A
future GitHub Actions workflow will run backend tests and the frontend build,
then build and push both images to GHCR. The university server will authenticate
to GHCR with a read-only token and pull the selected tag.

## Reliability

- Each service has `restart: unless-stopped`.
- Docker health checks verify FastAPI, LangGraph, and Nginx independently.
- Compose startup ordering uses health dependencies where supported, while
  health checks remain the source of truth after startup.
- Container logs use Docker's JSON driver with bounded file size and rotation
  count.
- Production commands use exec-form process commands and do not invoke the
  local `scripts/start-system.ps1` development launcher.
- The first deployment does not request GPU access from Docker.
- The first deployment runs one LangGraph agent container and uses its
  file-backed `.langgraph_api` persistence; it does not add Redis or PostgreSQL.

## Operations

The deployment README will document:

- installing Docker Engine and the Compose plugin on the server;
- logging into GHCR with a read-only package token;
- creating `.env` from `.env.example`;
- starting with `docker compose up -d`;
- stopping with `docker compose down` without deleting the uploads volume;
- viewing service logs with `docker compose logs -f [service]`;
- checking status and health with `docker compose ps`;
- updating with `docker compose pull` followed by `docker compose up -d`;
- rolling back by selecting a previous `IMAGE_TAG`, pulling it, and recreating
  the services; and
- backing up and restoring the named uploads volume.
- backing up and restoring the named LangGraph persistence volume;
- the single-node and limited-user operating boundary; and
- the future scalability work tracked in issue #81.

The frontend is the normal user entrypoint. FastAPI and LangGraph ports may be
published for administration or evaluation, but they are not required to be
publicly reachable if Nginx proxies the required traffic.

## Testing

Implementation verification will include:

- `docker compose config` with the example environment;
- backend unit tests in the supported backend working directory;
- frontend production build;
- Docker image builds for the backend and frontend;
- container health checks and service-to-service connectivity;
- a smoke test of the frontend, FastAPI health endpoint, and LangGraph health
  endpoint; and
- confirmation that uploaded data and chat sessions remain present after
  container recreation.

The deployment must not be described as horizontally scalable. Larger usage
requires the PostgreSQL/Redis architecture and operational work tracked in
issue #81.

The implementation must not alter unrelated worktree changes in the
evaluation subsystem.
