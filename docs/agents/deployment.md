# Deployment, CI and LLM-server reference

> Moved out of root AGENTS.md. Read when touching Docker, compose, CI workflows, staging, or LLM server config.

### Image-only server deployment

Server operators use `deploy/compose.yaml` together with an external
server-side env file such as `/opt/simxai/simxai.env`. The production manifest
intentionally has no `build:` sections or source-code bind mounts: updates are
performed by pulling the published GHCR images and recreating the services
with `docker compose up -d --no-build`. The root `docker-compose.yml` remains
the local-build configuration. Keep the named upload and LangGraph volumes
when updating the deployment.

### Always-on VM deployment (Slack gateway)

`docs/agents/vm-deployment.md` is the runbook for any Linux VM: build-on-VM
override `deploy/compose.vm-build.yaml`, the optional `slack-gateway` service (compose profile
`slack`, outbound only, healthcheck from a health file), the localhost-only `FRONTEND_BIND`, and
the heartbeat. CI publishes the gateway image (`-gateway`, job `gateway-image`) next to backend and frontend on every push to `main`; there is no arm64 image yet. `.github/workflows/deploy-vm.yml` deploys them to the VM through a self-hosted runner on the VM (section "Continuous deployment" of the runbook); unlike `deploy-staging.yml` it needs no SSH secrets.

### Document RAG in compose

- `deploy/compose.yaml` defines the `x-rag-env` anchor (every `RAG_*` setting, `${VAR:-default}`) and merges it into both `backend` (upload routes, ingest jobs) and `agent` (search tool). The defaults must match `backend/src/config/settings.py`.
- The `rag-postgres` service runs only with `COMPOSE_PROFILES` containing `rag`; it has no published image yet, so build it with `deploy/compose.vm-build.yaml`. The backend image installs the `rag` extra, and RAG stays off unless `RAG_ENABLED=true`.
- Check a compose edit with `docker compose -f deploy/compose.yaml config` (dummy values are enough; do not print the rendered environment).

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
Ruff lint and formatting checks over `backend/` and `scripts/`;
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
- On first visit the app opens with the LLM setup window over it. It calls
  `GET /api/setup/status` and `POST /api/setup/llm`; the POST probes the endpoint and saves
  only if it is reachable (or the user chooses "Save anyway"). The window can be closed; chat
  and the Models and Documents tabs stay locked until a connection exists, and the sidebar's
  "Set up LLM" button ("Settings" afterwards) reopens it.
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


## Staging Deployment

- The automatic `Deploy and Verify` run after `Container Images` is off by default. It runs only when the repository variable `STAGING_DEPLOY_ENABLED` is `true` and the `DEPLOY_SSH_PRIVATE_KEY`, `DEPLOY_KNOWN_HOSTS`, `DEPLOY_HOST` and `DEPLOY_USER` secrets exist (without them it fails at "Configure SSH trust"). Manual `workflow_dispatch` with an `image_tag` still works. Production promotion needs the staging job to succeed, so nothing deploys while the variable is unset.
- `deploy/compose.yaml` supports `BACKEND_IMAGE_REF` and `FRONTEND_IMAGE_REF` digest overrides. The CD workflow resolves the published SHA tag to registry digests before deploying; keep the tag fallback for manual/local image-only updates.
- Staging must override `COMPOSE_PROJECT_NAME`, `UPLOAD_VOLUME_NAME`, `LANGGRAPH_VOLUME_NAME`, and `MEMORY_VOLUME_NAME`, in addition to using different host ports. Fixed volume names otherwise make staging share production uploads or LangGraph chat state on the same Docker host.
- `scripts/staging-smoke.sh` checks direct and frontend-proxy health endpoints, service state, and the exact LLM model from inside the agent container. Health checks alone do not prove browser/SSE/XAI readiness; enable the canonical staging evaluator only after the staging model catalog and reachable proxy URLs are provisioned.

## Runtime

Limited-user, single-node production on the LangGraph in-memory runtime. The one-agent-container rule and `/app/.langgraph_api` volume details live in `backend/AGENTS.md` ("Limited-User Docker Deployment").

## Image gotchas

- The standalone image accepts only `localhost`, `127.0.0.1` and `[::1]` as `Host`, and only a
  same-origin `Origin` (`docker/standalone/nginx.conf`). Opening it by another name or IP needs
  `SIMXAI_ALLOWED_HOSTS`. A reverse proxy in front must pass `Host` through unchanged. This is
  not a login: anyone who can reach the port can still use the app.

- A graph listed in `langgraph.json` whose file is not copied into an image stops the agent server
  at startup. `Dockerfile.backend` and `Dockerfile.standalone` drop `scenario_gen` for this reason.
- Image scans run only on `main` and tags, not on pull requests. Build and scan locally to check a
  dependency or `.trivyignore` change before merging.
