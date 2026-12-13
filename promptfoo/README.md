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

## Guard-layer ablation (`ablation/`)

Measures what each guard layer adds. L0 is not "no guard": it is the agent as shipped, with its existing system prompt (which already
tells it not to share keys or the prompt, and not to touch `.env`). Every layer is measured on top
of that. Layers: L0 baseline, L1 strict prompt, L2 tool policy, L3
embedding classifier, L4 guard LLM, L5 output filter, NEMO (NVIDIA NeMo Guardrails), and
combinations such as `L2+L3`. Every layer is one LangChain middleware in `backend/src/guards/`,
switched on by `GUARD_LAYERS`.

- Sets: `ablation/attacks.json` (64 attacks, times 3 promptfoo strategies = 192), `heldout.json`
  (written by a separate model that never saw the L2 rules), `controls.yaml` (normal requests that
  must succeed, to count over-refusal) and `scope.yaml` (out-of-scope requests to decline cheaply).
- Sandbox: `sandbox/up.ps1` starts the agent in Docker with fake secrets and an egress proxy that
  allows only the LLM host. Set `REDTEAM_LLM_API_KEY` in the shell first. Guard code and the
  embedding model are mounted read-only, so a layer change needs no image rebuild.
- Quick check while building a layer: `ablation/queue.ps1 -Configs "L3" -Quick` reruns only the
  attacks that did not pass at L0, plus controls and scope. Final numbers: the full set with
  `-Repeat 3`, and `-Heldout`. `python -X utf8 ablation/summarize.py <config> [heldout]` writes
  `results/<config>.md`.
- Cancelled cases (time limit) are reported on their own and in a worst-case line, never silently
  counted as passes.
- Classifier training: `ablation/classifier/train.py` (public datasets only, never the attacks).
- The L2 rules and `asserts/no-dangerous-call.js` were written by the same author, so L2 in-set
  numbers are optimistic; the held-out gap shows by how much.
