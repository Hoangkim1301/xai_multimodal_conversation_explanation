# 0008. Plugin contract; document RAG is the first plugin

Status: proposed (2026-12-05)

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
