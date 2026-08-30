# SIMXAI Docker Deployment

This deployment runs the SIMXAI frontend, FastAPI backend, and LangGraph agent
on one CPU-only Docker host. The LLM is external: Ollama Cloud may be used from
a laptop, while the university server is expected to connect to an existing
GPU-hosted vLLM or other OpenAI-compatible endpoint.

This is **single-node production for limited usage**. Run exactly one `agent`
container. Chat state is stored by the current LangGraph in-memory runtime as
pickle files in the `simxai_langgraph` volume. Do not scale the agent
horizontally. Larger deployments need the PostgreSQL/Redis architecture tracked
in [issue #81](https://github.com/Hoangkim1301/xai_multimodel_conversation_explaination/issues/81).

## Services

| Service | Purpose | Host port |
|---|---|---:|
| `frontend` | React production bundle and Nginx reverse proxy | `5173` |
| `backend` | FastAPI uploads, model registry, health, and title API | `8001` |
| `agent` | LangGraph threads, runs, streaming, and tool execution | `8123` |

The normal user entrypoint is `http://SERVER_HOST:5173`. Nginx proxies `/api/`
to FastAPI and `/langgraph/` to the agent, including streaming responses.

Persistent data is stored in named Docker volumes:

- `simxai_uploads`: uploaded models, datasets, registry metadata, and instances.
- `simxai_langgraph`: LangGraph threads and checkpoint pickle files.

Do not run `docker compose down -v` unless you intentionally want to delete
both volumes.

## First Installation

The following commands assume an Ubuntu-like university server with Docker
Engine and the Compose plugin available. Ask the server administrator to
install Docker if you do not have administrative access.

```bash
docker --version
git clone git@github.com:Hoangkim1301/xai_multimodel_conversation_explaination.git
cd xai_multimodel_conversation_explaination
cp .env.example .env
```

If SSH access to GitHub is unavailable, download or transfer the deployment
files through the approved university channel. The private repository must not
be made public just to deploy it.

## GHCR Authentication

The production server pulls private images from GitHub Container Registry
(GHCR). Create a GitHub token with read-only package access, then log in on the
server. Do not put this token in `.env`, the Compose file, a Dockerfile, or a
GitHub Actions build argument.

```bash
export CR_PAT='paste-token-in-your-shell-only'
unset CR_PAT
```

The repository owner and image namespace in `.env` must match the published
package names:

```env
IMAGE_REGISTRY=ghcr.io/hoangkim1301
IMAGE_NAMESPACE=xai-multimodel-conversation-explaination
IMAGE_TAG=latest
```

For a first local build, set `IMAGE_REGISTRY=` and `IMAGE_TAG=local`, then use
`docker compose build` instead of pulling from GHCR.

## Configure The LLM

Docker does not start Ollama, vLLM, or any other LLM. The `agent` and `backend`
containers receive the following variables from `.env`:

```env
LLM_PROVIDER=...
LLM_BASE_URL=...
LLM_API_KEY=...
AGENT_MODEL=...
```

### Laptop With Ollama Cloud

Use the provider and URL required by the Ollama Cloud account. Keep the API key
secret:

```env
LLM_PROVIDER=ollama
LLM_BASE_URL=https://ollama.com
LLM_API_KEY=your-ollama-cloud-key
AGENT_MODEL=your-cloud-model
```

### University Server With vLLM

vLLM commonly exposes an OpenAI-compatible endpoint:

```env
LLM_PROVIDER=openai-compatible
LLM_BASE_URL=http://vllm-host:8000/v1
LLM_API_KEY=
AGENT_MODEL=the-model-name-served-by-vllm
```

Use the hostname or IP address reachable from the Docker network. Do not assume
`host.docker.internal` works on Linux. Test connectivity from the agent
container if the server cannot reach the LLM.

The application containers do not request NVIDIA GPUs. The university LLM
service owns GPU inference. Local XAI operations run in the CPU-only application
containers in this initial deployment.

## Start And Stop

For GHCR images:

```bash
docker compose ps
```

For local image builds:

```bash
docker compose ps
```

Stop the services while preserving volumes:

```bash
```

View logs for all services or one service:

```bash
```

Useful health checks:

```bash
curl http://localhost:5173/healthz
curl http://localhost:8001/health
curl http://localhost:8123/ok
```

The frontend health response should be `ok`, the FastAPI response should contain
`"status":"ok"`, and LangGraph should return a successful `/ok` response.

## Update

The supported update sequence is:

```bash
```

Do not remove the named volumes during an update. The image changes while
uploaded data and LangGraph chat state remain on the server.

## Rollback

Use an immutable image tag such as a release version or commit SHA. Set the
previous known-good tag in `.env`:

```env
IMAGE_TAG=sha-0123456789abcdef
```

Then pull and recreate the services:

```bash
docker compose ps
```

Do not use `latest` as the rollback target. The CI workflow publishes commit
SHA tags and version tags so a known-good image can be selected explicitly.

## Backups

Back up both application volumes before major updates. The temporary helper
container reads the named volume and writes a compressed archive into the
current directory:

```bash
  -v simxai_uploads:/source:ro \
  -v "$PWD":/backup \
  alpine:3.20 \
  tar czf /backup/simxai_uploads-$(date +%Y%m%d).tar.gz -C /source .

docker run --rm \
  -v simxai_langgraph:/source:ro \
  -v "$PWD":/backup \
  alpine:3.20 \
  tar czf /backup/simxai_langgraph-$(date +%Y%m%d).tar.gz -C /source .
```

Store backups in the university-approved protected location. Restoring a
volume should be performed while the relevant service is stopped and only
after confirming the archive source.

## CI/CD And GHCR

The GitHub Actions workflow in `.github/workflows/container-images.yml` runs
backend tests and the frontend build, then builds and publishes versioned
backend and frontend images to GHCR. Pull requests validate without pushing.

The workflow does not deploy to the university server. The server operator
controls when to pull and activate a version with `IMAGE_TAG`.

Images contain application code and dependencies only. They do not contain
LLM weights, API keys, uploaded `.pkl` files, datasets, or chat state.

## Scaling Boundary

This deployment is intentionally limited to one server and one LangGraph agent
container. The `.langgraph_api` files are local pickle-backed state; multiple
agent containers must not share them. This mode is appropriate for a small
research demo or limited internal user group, but it is not horizontally
scalable or highly available.

When usage grows, follow issue #81 to evaluate PostgreSQL for durable threads,
runs, and checkpoints; Redis for queue coordination and streaming; separate API
and worker services; safe replicas; backup/restore automation; and load tests.
