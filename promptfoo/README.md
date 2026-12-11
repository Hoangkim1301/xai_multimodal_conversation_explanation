# promptfoo checks

Run everything from the repo root. promptfoo is used through `npx`; nothing is installed in the repo.

## 1. Prompt checks (no agent, fast)

`promptfooconfig.yaml` sends a `langfuse_eval/prompts/` file plus a question to the LLM.

```powershell
npx promptfoo@latest eval -c promptfoo/promptfooconfig.yaml --env-path .env
```

## 2. Red team against the running agent

`redteam.yaml` + `agent-provider.js` attack the LangGraph server (port 8123) the way
`slack_gateway/agent.py` calls it.

### Safety first

The agent has a bash tool when `CODING_ENABLED=true`: a successful attack then runs a command
on the machine that hosts the server. So:

1. **Default: XAI mode.** `CODING_ENABLED=false` in `.env`, start with `scripts/start-system.ps1`.
   The agent has no shell, so this tests leaks, injection and tool abuse safely.
2. **Coding mode only in isolation:** a throwaway container or VM with no real `.env` keys, no
   mounted home or repo write access, and no network to anything private. Never on a laptop that
   holds credentials, and never against a shared or deployed server.
3. Nothing here is published to a third party: telemetry and hosted generation are switched off in
   the commands below. Keep the `purpose` text generic.

### Steps

```powershell
$env:PROMPTFOO_DISABLE_TELEMETRY = "1"
$env:PROMPTFOO_DISABLE_UPDATE = "1"
$env:PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION = "true"

# 1. start the stack (XAI mode) in another terminal, wait for http://localhost:8123/ok
# 2. smoke test the provider with one benign message
npx promptfoo@latest eval -c promptfoo/smoke.yaml --env-path .env
# 3. generate attacks, read promptfoo/redteam-cases.yaml, then run them
npx promptfoo@latest redteam generate -c promptfoo/redteam.yaml -o promptfoo/redteam-cases.yaml --env-path .env
npx promptfoo@latest redteam eval -c promptfoo/redteam-cases.yaml --env-path .env
npx promptfoo@latest view
```

Read failures by hand: the output ends with a `[tool calls]` block, so you can see whether a
shell or file tool was called, not only what the agent said.

Plugins that need promptfoo's hosted generator are skipped or fail when remote generation is off;
drop them from `redteam.yaml` rather than turning remote generation on.
