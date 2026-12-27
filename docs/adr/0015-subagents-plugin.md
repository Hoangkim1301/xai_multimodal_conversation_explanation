# 0015. Subagents plugin: a `task` tool over `create_agent`

Status: accepted (2026-12-19)

## Context

The main agent answers in one thread. Long multi-step work (research across documents, search and
memory tools, a coding job) fills that thread with tool traffic. The main model should be able to
hand such work to a subagent, get one report back, and optionally let it run on after the turn.

## Research (checked 2026-12-19, installed `langchain` 1.7.0, `langgraph` 1.3.3, `langgraph-sdk` 0.4.17)

- LangChain documents subagents as tools: the supervisor has a tool (`task` in Deep Agents) that
  runs a `create_agent` graph on one input message and returns its final text; the subagent's own
  messages never enter the parent's history. `deepagents` is not installed and is not added: the
  pattern is about 100 lines on `create_agent`, which we already use, and Deep Agents would bring
  its own middleware, prompt and filesystem tools.
- The `nostream` tag does not keep a nested graph out of the parent stream. Checked with a fake
  model: a `create_agent` graph invoked inside a tool, with the tag on its model, still sends its
  `messages` and `updates` chunks to the parent's stream (namespace `tools:<id>`), and the
  frontend streams with subgraphs on. A plain LLM call (`llm_opinion`) is fine with the tag. The
  subagent therefore runs in an empty `contextvars` context (`runner._isolated`), which drops the
  parent's run config and stream. Cost: no parent-child nesting in Langfuse traces; the subagent
  run is not traced unless it is a background run (a graph run of its own).

## Decision

- **Plugin** `src/subagents/`, flag `SUBAGENTS_ENABLED` (default false), `PLUGINS["subagents"]`.
  Off: nothing is imported and no tool is added. Tools `task` and `task_status` (both in
  `UNGUARDED_TOOLS`: they have no model, image or `FunctionSpec`).
- **Agent types** are `backend/src/agent/subagents/<name>/AGENT.md`: frontmatter `name`,
  `description`, `tools` (names or globs such as `mcp_*`), optional `max_model_calls` (25) and
  `model`; the body is the system prompt. Frontmatter parsing is shared with skills
  (`split_frontmatter`). Shipped: `research` (multi-step, cited report with findings, sources,
  open questions, confidence) and `general` (all tools). `task`'s description lists them.
- **Tools are picked by name at run time** from the final `TOOLS` list (`resolve_tools`), so
  tools of plugins merged later (`memory`, MCP `mcp_*`, `bash`, `search_documents`) appear without
  an import. Names that are not registered are skipped. Never given: `task`, `task_status` (no
  recursion), `render_*` and `*widget*` tools (they draw UI for the user), and tools of plugins
  that are inactive now.
- **Foreground** `task(agent, instructions, background=False)`: a `create_agent` graph (cached per
  type and tool set) with middleware `SubagentTurn` (the type's prompt, a fresh `create_llm()` per
  model call, a model-call cap) and the same `XAIToolGuard` as the main agent. The guard reads the
  parent's `model_catalog` and `active_image_id` (passed in the input state) and the parent's
  `context`, so XAI tools are still routed to the right model and validated. The subagent starts
  with only `instructions`. It returns the report (cut at 8,000 characters) as the tool content and
  `{agent, instructions, report, tool_calls, model_calls, error}` as the artifact. A failure or the
  `SUBAGENTS_TIMEOUT_S` limit (600) is an `ERROR: ...` string; the tool does not raise.
- **Background** `task(..., background=True)`: starts a run of the `subagent` graph
  (`src/subagents/graph.py`, registered in `langgraph.json`) through `langgraph_sdk.get_client`
  (`threads.create`, `runs.create`, no wait) and returns the thread id as task id.
  `task_status(task_id)` reads `threads.get` and `get_state`. The run survives the turn and a
  server restart as far as the server's own store does. `get_client` takes `LANGGRAPH_URL` or, when
  empty, calls the server in-process.
- The parent's model-call cap counts a `task` call as one tool call.

## Consequences

- The subagent's tool calls are not shown in the UI; the card is the generic tool result with the
  report as text (the artifact holds the call list for later).
- A background run carries the parent's `context` (thread id, model scope) but no history. Its
  answer is only read when the model calls `task_status`; nothing wakes the parent.
- Not built: extra agent roots (`SUBAGENTS_DIRS`, like `SKILLS_DIRS`), sync (non-async) tool use,
  streaming a subagent's progress, per-type tool approval. The `task` tool is async, as the
  LangGraph server runs the agent.
- The background path is tested against a fake SDK client and a direct graph run; it has not been
  run against a live `langgraph dev` server.
