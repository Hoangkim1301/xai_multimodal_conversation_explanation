# 0008. Plugin contract; document RAG is the first plugin

Status: accepted (2026-12-05)

## Context

The project should grow from a seminar demo into a general agent: an XAI assistant, an always-on
agent, a coding agent and an orchestrator. Tools are already discovered by folder and the prompt
is assembled per request, but XAI behaviour is baked into the core prompt and the model catalog.
Document RAG is the first feature that does not belong in the core.

## Decision

- A plugin is a folder that may supply tools, a skill (short description plus on-demand
  instructions), config settings, API routes, frontend components and a startup check.
- The core knows only this contract. An off plugin loads nothing: no import, tool, prompt text,
  connection or compose service.
- Build the contract minimally while building RAG. Do not build the other profiles now.
- Moving the XAI tools and prompt into a plugin is a later step, gated by an eval-parity check:
  pass^k on the existing `langfuse_eval` suite, with the prompt shipped under a new Langfuse label
  and compared to the current label.
- Profiles (XAI assistant, always-on, coding, orchestrator) are a plugin list, a generic prompt
  and a runtime mode. Always-on, coding and orchestrator profiles need authentication, sandboxing
  and budgets first, and are out of scope here.

## Consequences

- Core latency and prompt size are unaffected when a plugin is off.
- Skills that load on demand also reduce prompt size.
- `AGENTS.md` and `backend/AGENTS.md` need a section on the plugin layout once it exists.

What was built (#246, #251, #253): `agent/plugins.py` defines a frozen `Plugin` dataclass with
`name`, `tools`, `skill`, `settings`, `routes`, `startup_check`, and two per-call hooks added
during RAG: `active` (a gate read on each model call; `None` means always) and `history` (a
transform of the messages the model sees; stored messages are unchanged). `TurnPlugins` applies
them: an inactive plugin's tools are hidden and its skill text is left out, and a failing gate
counts as inactive. `load_plugins` imports only enabled entries and runs `startup_check`;
`PluginUnavailable` skips that plugin with a warning. The `rag` plugin is the only entry
(`src/rag/plugin.py`). Other profiles stay unbuilt, as this ADR says.
