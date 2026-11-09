# Local Langfuse stack

Self-hosted Langfuse for SIMXAI tracing and evaluation. Local only: every port is bound to
`127.0.0.1` and telemetry is off. It is **not** hardened for shared use.

## Start

```powershell
powershell -File scripts\langfuse-init-env.ps1     # once; creates langfuse\.env (git-ignored)
docker compose -f langfuse\compose.yaml up -d
docker compose -f langfuse\compose.yaml logs -f langfuse-web   # wait for "Ready" (2-3 minutes)
```

UI: http://localhost:3000. Log in with the `LANGFUSE_INIT_USER_*` values in `langfuse\.env`.
The project `simxai-eval` and its API keys are created on first start from the
`LANGFUSE_INIT_PROJECT_*` values.

## Use it from the agent

Tracing is wired into `scripts/start-system.local.ps1` (git-ignored): it sets
`LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from `langfuse\.env` before
`start-system.ps1` launches the LangGraph server. To turn tracing off, set
`$LangfuseTracingEnabled = $false` in that file (or comment the block out) and restart the
system. To enable it again, flip it back to `$true`.

Manually, the same three variables work in any shell that starts `langgraph dev`:

```powershell
$env:LANGFUSE_HOST = "http://localhost:3000"
$env:LANGFUSE_PUBLIC_KEY = "<LANGFUSE_INIT_PROJECT_PUBLIC_KEY from langfuse\.env>"
$env:LANGFUSE_SECRET_KEY = "<LANGFUSE_INIT_PROJECT_SECRET_KEY from langfuse\.env>"
```

Install the SDK in the same environment: `pip install "langfuse>=5,<6"` (Python 3.11 or newer).
Leave the variables unset and the agent behaves exactly as before. An agent running in
Docker cannot reach `localhost`; use a host-gateway address instead.

## Stop, reset, upgrade

- `docker compose -f langfuse\compose.yaml down` keeps your data.
- `docker compose -f langfuse\compose.yaml down -v` **deletes all data**; run it before
  regenerating `langfuse\.env` with `-Force`.
- Before changing `LANGFUSE_IMAGE_TAG`, back up Postgres and ClickHouse; there is no
  automatic downgrade. Keep the tag at 4.59.0 or newer (the Python SDK v5 minimum).

## Not hardened

For anything beyond one developer machine, work through the spec's production checklist:
change all secrets, TLS through a reverse proxy, expose only the web service, backups with a
tested restore, log rotation, resource limits, pinned upgrades.
