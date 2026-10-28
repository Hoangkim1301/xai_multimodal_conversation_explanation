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

## Automatic Staging And Production Promotion

The repository includes `.github/workflows/deploy-staging.yml` for the agreed
release path:

```text
main merge -> Container Images -> staging deploy and smoke test
           -> protected production approval -> production deploy and smoke test
```

The workflow resolves the published `sha-<short-commit-sha>` tags to registry
digests, then deploys those immutable backend and frontend image references.
It copies only the deployment manifest and smoke-test script to the server; it
does not copy source code or the server-side environment file. A failed
staging job prevents the production job from becoming eligible.

Staging must be a separate Compose stack. Start with
`deploy/simxai.staging.env.example`, copy it to
`/opt/simxai-staging/simxai.env`, and replace the LLM placeholders. The example
uses ports `5174`, `8101`, and `8124`, plus separate upload and LangGraph
volumes. Do not point staging at the production volume names.

Configure the GitHub `staging` and `production` environments with these secrets:

- `DEPLOY_HOST`, `DEPLOY_USER`, and `DEPLOY_PORT` (optional; defaults to `22`)
- `DEPLOY_SSH_PRIVATE_KEY`
- `DEPLOY_KNOWN_HOSTS` containing the verified SSH host key

The server must already have Docker Compose, the server-side `.env` file, and a
read-only GHCR login. The LLM endpoint must be reachable from the `agent`
container. RDP access is not used by the workflow; unattended deployment needs
SSH access from GitHub Actions or a university self-hosted runner.

The staging smoke test checks frontend `/healthz`, FastAPI `/health`,
FastAPI through `/api/health`, LangGraph through `/langgraph/ok`, all three
running services, and the exact configured LLM model from inside the agent
container. Health-only success is therefore not treated as application
readiness. After the staging model catalog and test fixtures are provisioned,
set these `staging` environment variables to `true` and the externally
reachable proxy URLs to enable the canonical SSE/XAI evaluation:

- `STAGING_EVALUATION_ENABLED=true`
- `STAGING_LANGGRAPH_URL=https://staging.example/langgraph`
- `STAGING_API_URL=https://staging.example/api`

The browser-specific authenticated checks still coordinate with the separate
authentication and browser-test issues; do not expose an unauthenticated
staging endpoint to the public internet.

The production environment must have required reviewers configured in GitHub
repository settings. This is what makes the production step a manual approval
after staging, rather than an automatic deployment. A rollback is a manual
`workflow_dispatch` run with a previously verified immutable `image_tag`; the
workflow then applies that tag through the same protected production gate.

Persistent data is stored in named Docker volumes:

- `simxai_uploads`: uploaded models, datasets, registry metadata, and instances.
- `simxai_langgraph`: LangGraph threads and checkpoint pickle files.

Do not run `docker compose down -v` unless you intentionally want to delete
both volumes.

## First Installation

The following commands assume an Ubuntu-like university server with Docker
Engine and the Compose plugin available. Ask the server administrator to
install Docker if you do not have administrative access. The server does not
need a clone of this source repository. Obtain these two deployment files from
the approved release/deployment channel:

- `deploy/compose.yaml`
- `deploy/simxai.env.example`

```bash
docker --version
sudo mkdir -p /opt/simxai
# Copy compose.yaml into /opt/simxai/compose.yaml.
# Copy simxai.env.example into /opt/simxai/simxai.env.
sudo chmod 600 /opt/simxai/simxai.env
```

Edit `/opt/simxai/simxai.env` with the exact LLM endpoint, model name, and
server-specific values. The source repository and application code are already
inside the GHCR images.

## GHCR Authentication

The production server pulls private images from GitHub Container Registry
(GHCR). Create a GitHub token with read-only package access, then log in on the
server. Do not put this token in `.env`, the Compose file, a Dockerfile, or a
GitHub Actions build argument.

```bash
docker login ghcr.io --username Hoangkim1301
```

When prompted, enter a token with read-only package access. Do not put the token
in `simxai.env`, the Compose file, a Dockerfile, or a GitHub Actions build
argument. Docker stores the registry credential in its local credential
configuration.

The image tag in `simxai.env` selects the published version:

```env
IMAGE_TAG=latest
```

For local development builds, continue using the root `docker-compose.yml` and
the local `.env`. The production `deploy/compose.yaml` is intentionally
image-only.

## Configure The LLM

Docker does not start Ollama, vLLM, or any other LLM. The `agent` and `backend`
containers receive the following variables from `/opt/simxai/simxai.env`:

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

Validate and start the image-only production deployment:

```bash
docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml config --quiet

docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml pull

docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml up -d --no-build

docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml ps
```

The production manifest has no `build:` sections and does not require source
code on the server. The normal user entrypoint is
`http://SERVER_HOST:5173`.

Stop the services while preserving volumes:

```bash
docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml down
```

View logs for all services or one service:

```bash
docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml logs -f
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
docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml pull

docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml up -d --no-build
```

Do not remove the named volumes during an update. The image changes while
uploaded data and LangGraph chat state remain on the server.

## Rollback

Use an immutable image tag such as a release version or commit SHA. Set the
previous known-good tag in `/opt/simxai/simxai.env`:

```env
IMAGE_TAG=sha-0123456789abcdef
```

Then pull and recreate the services:

```bash
docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml pull

docker compose --env-file /opt/simxai/simxai.env \
  -f /opt/simxai/compose.yaml up -d --no-build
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
the reusable validation, then scans, builds and publishes versioned
backend and frontend images to GHCR. Pull requests validate without pushing.

The workflow does not deploy to the university server. The server operator
controls when to pull and activate a version with `IMAGE_TAG`.

Images contain application code and dependencies only. They do not contain
LLM weights, API keys, uploaded `.pkl` files, datasets, or chat state.

## Image Supply Chain

Every pull request builds both images without pushing them and scans them with
Trivy for operating-system and application-dependency vulnerabilities. The
scan table appears in the job summary of "Build container images".

- **Gate:** CRITICAL and HIGH findings that have a fix available fail the job.
  Findings without a fix are not gated.
- **Exceptions:** add the vulnerability ID to `.trivyignore` with a reason, an
  owner, and an expiry date; the exception is reviewed in the pull request.
- **SBOM:** an SPDX SBOM per image (`sbom-*.spdx.json`) is attached to the
  workflow run as the `image-supply-chain-<commit>` artifact (kept 90 days).
  BuildKit also attaches an SBOM attestation to each published image.
- **Provenance:** published images carry BuildKit SLSA provenance
  (`mode=max`) recording the source commit and workflow.
- **Digests:** `release-metadata.json` in the same artifact, and the job
  summary, list the backend and frontend image digests and tags.
- **Deployable references:** use `sha-<commit>` or release tags (or the digest).
  `latest` is a convenience tag only.

Verify an image before deploying it:

```bash
docker buildx imagetools inspect ghcr.io/OWNER/xai-multimodel-conversation-explaination-backend:sha-COMMIT
docker buildx imagetools inspect ghcr.io/OWNER/xai-multimodel-conversation-explaination-backend:sha-COMMIT --format '{{ json .Provenance }}'
docker buildx imagetools inspect ghcr.io/OWNER/xai-multimodel-conversation-explaination-backend:sha-COMMIT --format '{{ json .SBOM }}'
```

The `Digest:` printed by the first command must match the digest recorded in
`release-metadata.json` for that commit. GitHub artifact attestations
(`actions/attest-build-provenance`) are not used because they depend on the
repository plan for private repositories; BuildKit provenance is used instead.

## Scaling Boundary

This deployment is intentionally limited to one server and one LangGraph agent
container. The `.langgraph_api` files are local pickle-backed state; multiple
agent containers must not share them. This mode is appropriate for a small
research demo or limited internal user group, but it is not horizontally
scalable or highly available.

When usage grows, follow issue #81 to evaluate PostgreSQL for durable threads,
runs, and checkpoints; Redis for queue coordination and streaming; separate API
and worker services; safe replicas; backup/restore automation; and load tests.
