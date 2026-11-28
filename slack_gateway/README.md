# Slack gateway

Lets a group use the SIMXAI agent from Slack. Pure transport: it forwards messages to the
LangGraph server (port 8123) and posts the answer back. Phase 1 runs on your laptop via
Slack Socket Mode, so no public URL is needed.

## Behavior

- A top-level `@bot` mention in an allowed channel starts a **Session**: one Slack thread =
  one LangGraph thread = one new chat. The bot answers every reply in that Slack thread
  without a new mention. It ignores threads it did not start.
- The LangGraph thread id is `uuid5` of team, channel and Slack thread ts, so Sessions survive
  gateway restarts (LangGraph persists threads in `.langgraph_api/`).
- Messages in one Session are handled one at a time, in order. A working reaction shows on
  the message while it waits or runs.
- Each message is sent as `[display name]: text` so the agent can tell speakers apart.
- Replies are text, then one explanation image per tool call that returned one
  (`original_overlay_b64`, then `overlay_b64`, then `heatmap_b64`). No tool trace or reasoning.
- Text and tabular input only. No file uploads, no DMs.
- The LLM (`LLM_*`, `AGENT_MODEL`) and the classifier models are whatever the running system
  uses. The gateway does no model selection.

## Slack app setup

1. Create an app, enable **Socket Mode**, and create an app-level token (`connections:write`).
2. Bot token scopes: `app_mentions:read`, `chat:write`, `channels:history`, `groups:history`,
   `reactions:write`, `users:read`, `files:write`.
3. Subscribe to bot events: `app_mention`, `message.channels`, `message.groups`.
4. Install to the workspace and invite the bot to the channels you allow.

## Run

Start the system first (LangGraph on 8123), set the three Slack variables in the repo-root
`.env` (see `.env.example`), then from the repo root:

```powershell
.venv\Scripts\python.exe -m slack_gateway
```

It exits with a clear message if a setting is missing or the LangGraph server is unreachable.
Dependencies: `pip install -r slack_gateway/requirements.txt`.

`scripts/start-system.ps1` also starts the gateway in its own window, after the LangGraph
server is up. Set `SLACK_GATEWAY_ENABLED=false` in the repo-root `.env` to skip it. Do not
run a second copy by hand while it is running: two gateways on one Slack app both answer.

## Health reporting (optional)

- `GATEWAY_HEALTH_FILE`: a file the gateway touches while healthy (Docker's healthcheck reads it).
- `GATEWAY_HEARTBEAT_URL`: an uptime-monitor ping URL, called only while healthy.
- `GATEWAY_REPORT_INTERVAL`: seconds between reports (default 60).

Healthy means Slack's Socket Mode connection is up and the LangGraph server answers. Unset, the
gateway reports nothing. For the always-on VM setup see `docs/agents/vm-deployment.md`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest slack_gateway/tests
```

## Not in phase 1

Idle expiry, rate limits, DMs, Slack file uploads, and a `/new` command.
