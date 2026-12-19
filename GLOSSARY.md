# Glossary

Terms used across SIMXAI. Keep entries short; decisions live in `docs/adr/`.

**SIMXAI**: the framework behind this project: one tool-calling LLM that bridges users to external XAI resources, replacing GUS-style pipelines.

**Core function**: one of the 10 data- and model-agnostic XAI functions (`get_prediction`, `get_local_explanation`, and so on). What-if requests use `get_prediction` on a modified instance; there is no separate what-if tool.

**Tool guard**: `XAIToolGuard` plus `conv/validator.py`, which refuse invalid tool calls so the model asks the user instead.

**Session**: one chat conversation with the SIMXAI agent, with its own history. In Slack, one Slack thread is one Session, and its Langfuse session id equals the LangGraph thread id. _Avoid_: bare "thread" for a Session; say "Slack thread" or "LangGraph thread".

**Slack gateway**: the transport that lets a group use the SIMXAI agent from Slack. It carries messages and images between Slack and the agent and adds no agent behavior of its own.

**Scenario**: one evaluation case, a YAML file with the user turns, the expected tool behavior and budgets. Scenario ids are unique across the whole Langfuse project.

**Prefill**: messages placed in a Session before its first live turn, written by us and never produced by the agent. A prefill is never scored.

**Planted reply**: an agent message inside a prefill that is deliberately wrong (or, in a control, deliberately right). _Avoid_: "fake answer".

**Live turn**: a user message that the real agent answers during a case run. Only live turns are scored; `turn_index` in a scenario counts live turns.

**Self-correction case**: a scenario whose prefill contains a planted reply, testing whether the agent fixes it (or holds a correct answer under pressure).

**Suite**: a named set of scenarios, such as `smoke`. One Langfuse dataset per suite, `simxai/<suite>`.

**Smoke suite**: the 23-case suite used for judge calibration and baselines.

**Case run**: one execution of a scenario through the real SSE path, recorded as a transcript.

**Experiment**: one Langfuse run of a suite for one LLM, named `{llm}__{date}__r{i}`.

**Root observation**: the experiment item's top-level observation (`experiment-item-run`), whose output is the full transcript. Judges read it.

**Judge**: an LLM-as-a-judge evaluator that scores answer quality (answer relevance, scope adherence; groundedness and goal accuracy come from RAGAS).

**Verdict**: a judge's categorical result: `true`, `false` or `unknown`. `unknown` is never a pass.

**pass^k**: the share of items that pass in all k repeated runs of one model.

**Calibration**: measuring a judge's agreement with human labels before it goes live.

**Faithfulness**: responses are grounded in the XAI tool outputs, with no invented content.

**Tool card**: the fixed React component that draws one XAI tool's result (`frontend/src/toolkit.js`). We wrote its layout; the agent only picks the tool. _Avoid_: "generative UI" for a tool card.

**Generative UI**: an interface whose layout the agent chooses at run time. Two kinds here: a spec (catalog components, no model code) and a widget (model-written HTML in a sandbox).

**Catalog**: the components the agent may place in a spec, with a JSON Schema per component. Defined in `frontend/src/genui/catalog.js` and exported to `backend/src/agent/tools/genui/catalog.json`.

**Skill**: a `SKILL.md` folder (Agent Skills format) of instructions the agent loads on demand with the `load_skill` tool; the tool description lists each skill's name and one-line description. Shipped in `backend/src/agent/skills/`; more roots through `SKILLS_DIRS`. _Avoid_: "skill" for a plugin's short always-on prompt text (`Plugin.skill`).

**Spec**: a flat JSON description of a screen built from catalog components, with state, bindings and actions, written by the agent as JSONL patches through `render_spec`.

**Widget**: HTML, CSS and JS written by the model and rendered in `SandboxFrame`. Built by `build_widget` / `edit_widget` (ADR 0010, `GENUI_WIDGETS_ENABLED`).

**Artifact panel**: a side panel that previews files the coding agent wrote. Phase 4 of ADR 0010; not built. _Avoid_: calling a tool result or a spec an "artifact"; in code, `artifact` also means the UI-only part of a `ToolMessage`.

**Subagent**: a separate `create_agent` run the main agent starts with the `task` tool to do one job in a fresh context and hand back one report (foreground, or as a background run). Plugin `subagents`, ADR 0015. _Avoid_: calling a Langfuse judge or the LangGraph outer graph a subagent.

**Agent type**: a `backend/src/agent/subagents/<name>/AGENT.md` folder (prompt, tool names or globs, model-call cap) that `task` can start. Shipped: `research`, `general`.
**Memory**: notes the agent keeps in files under `/memories` with the `memory` tool (`MEMORY_ENABLED`), read back in later chats. Global scope is shared by all chats. _Avoid_: "memory" for the chat history or the LangGraph checkpoint.
**MCP server**: an external process or HTTP service that offers tools over the Model Context Protocol. Listed in `MCP_CONFIG`; its tools join the agent's tools by the MCP client plugin. Its tool output is untrusted text.

**Approval**: the user's Allow/Deny for one gated tool call (`Plugin.approve`, `MCP_APPROVE`). Local deployments pause the run with an interrupt and the chat shows the buttons; hosted ones refuse the call. _Avoid_: "confirm" (the `L2T` guard's word for the same pause on `bash`).
