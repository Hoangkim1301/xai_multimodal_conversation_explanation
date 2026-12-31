# 0012. MCP client plugin, with tool approvals in the UI

Status: accepted (2026-12-19)

## Context

The agent should use tools from MCP servers (GitHub, file systems, internal services) without a
code change per server. Checked 2026-12-19:

- The installed `langchain` 1.7.0 has `langchain.mcp.MCPAdapter` (beta, built on FastMCP). It
  takes a FastMCP `MCPConfig`, the `{"mcpServers": {...}}` file format that Claude Code, Cursor
  and others use, and `list_tools()` returns LangChain `BaseTool`s for `create_agent`. An MCP
  server's elicitation requests become LangGraph interrupts. The older `langchain-mcp-adapters`
  (`MultiServerMCPClient`) is replaced by it.
- assistant-ui treats MCP tool descriptions and results as untrusted and recommends an approval
  gate for tools with side effects. With the LangGraph runtime, LangChain's
  `HumanInTheLoopMiddleware` interrupt is shown by `useLangGraphRuntime` as Allow/Deny on the tool
  card, if the frontend loads pending interrupts and forwards the resume command.
- Our frontend has no interrupt handling today, although the `L2T` guard already pauses `bash`
  with `interrupt()` in local mode.

## Decision

### Plugin `mcp` (`src/mcp_client/`, `MCP_ENABLED`, default false)

The package is not named `mcp`, which would shadow the MCP SDK.

- `MCP_CONFIG`: absolute path to a JSON file in the `mcpServers` format. Per server, beside the
  FastMCP fields (`command`/`args`/`env`/`cwd` for stdio, `url`/`headers` for HTTP), our own
  optional keys are read and removed before the config reaches FastMCP:
  - `prefix` (default `<server>_`), prepended to each tool name.
  - `disabled_tools` (original names) and `approve` (original names, or `"*"`): calls of these
    tools pause for the user.
  - `enabled` (default true).
- Startup: one adapter per server, connected and listed once in the startup check, with a
  timeout (`MCP_CONNECT_TIMEOUT_S`, 15). A failing server is skipped with a warning; if none is
  left the plugin raises `PluginUnavailable`. Duplicate tool names stop startup (the registry
  already checks this).
- Tool calls run on the adapter's session; a call stops after `MCP_TOOL_TIMEOUT_S` (60) and
  returns an error string. Results longer than `MCP_MAX_RESULT_CHARS` (20,000) are cut with a note.
- MCP tools are in the guard's unguarded set (no model routing or `FunctionSpec`), computed from
  the loaded tools, not a fixed list.
- `env` values in the file may use `${VAR}`, expanded from the process environment, so tokens
  stay in `.env` and not in the JSON. The JSON file is git-ignored by default
  (`mcp.json`, with `mcp.example.json` committed).
- Stdio servers run commands with the server's rights. `scripts/start-system.ps1` refuses
  `MCP_ENABLED=true` with stdio servers while the Slack gateway is on, as it does for coding mode.

### Tool approvals

- Tools named in `approve` are gated by `HumanInTheLoopMiddleware(interrupt_on={...})`, allowed
  decisions approve and reject. The middleware runs inside `create_agent`, built once in
  `nodes.py`, with the gated names collected from loaded plugins (`Plugin.approve`, a new
  optional field holding tool names).
- Frontend: `useLangGraphRuntime` gets `load` returning `interrupts` from the thread state, and
  the stream forwards `config.command`. The tool card for a gated call shows Allow/Deny; the
  model sees a rejection as the tool result. Other interrupts (the `L2T` bash confirm, MCP
  elicitation) show a small generic prompt built on `useLangGraphInterruptState` and
  `useLangGraphSendCommand`.
- Hosted deployments (no user at the keyboard, the Slack gateway) cannot answer an interrupt:
  with `GUARD_TIER_MODE=hosted` a gated MCP call is refused instead of paused, like `L2T`.

### Not built

- MCP Apps (`ui://` widgets from servers): assistant-ui's renderer expects AI SDK metadata. Later,
  through `SandboxFrame`.
- Resources and prompts from MCP servers; only tools.
- Per-user servers or OAuth sign-in to a server.
- Hot reload of `mcp.json` (restart the agent).

## Consequences

- Any MCP server in the common config format works without code. The beta namespace may change;
  `fastmcp` is pinned and a test covers the adapter calls we use.
- The approval UI also serves the existing `L2T` bash confirm, which had no UI.
- MCP output is untrusted text in the model's context. `L3T` can screen it like other tool
  output when that guard layer is on.

## What was built (deviations from the plan above)

- 2026-12-24: the Features tab adds and removes URL servers. Command (stdio) servers stay
  file-only, because the API has no authentication. Both Python images install the `mcp` extra.

Kept to the smallest version that works:

- No own keys in the JSON (`prefix`, `disabled_tools`, `approve`, `enabled`) and no `${VAR}`
  expansion: FastMCP has none and the file is git-ignored. Server prefixes are FastMCP's own (server
  name, with several servers). Approvals are the setting `MCP_APPROVE` (explicit agent-visible tool
  names; `*` is not supported because the plugin is built before the tools are listed).
- No own timeout wrapper: our client times out after 300 s (`CALL_TIMEOUT_S`) and turns server
  errors into tool errors. Output is not truncated.
- One adapter per server, as planned (before 2026-12-30 one FastMCP client held all servers). A
  failing server is skipped with a warning; if all fail the plugin is `PluginUnavailable`.
- Unguarded: `Plugin.unguarded` flag; `XAIToolGuard(unguarded_tool_names(plugins))`.
  `UNGUARDED_TOOLS` is unchanged.
- Server elicitation is declined by a handler, since the UI has no form for it. `InterruptPrompt`
  answers only the `L2T` bash confirm.
- Approvals live in `agent/approvals.py`: `HumanInTheLoopMiddleware` with `GUARD_TIER_MODE=local`,
  else a small middleware that refuses the call. The UI uses `part.approval` /
  `respondToApproval` in our own `ToolCall`, because our tool cards replace the stock
  `ToolFallback`.
- Connections are kept open between calls (2026-12-30, `mcp_client/connections.py`), as OpenCode and
  Pi do. LangChain's tools connect per call by default. That loses an HTTP server's session, and
  with several servers in one FastMCP client it also restarted every stdio server on each call, so
  a browser lost its page.
  - All connections live in one background event loop, because the tools are listed and called from
    different loops and a connection belongs to the loop that opened it.
  - The startup check lists the tools and disconnects; the first call opens the connection that is
    then kept. FastAPI loads the plugin too, and would otherwise run a second copy of each server.
  - A lost connection is replaced on the next call. Only an expired HTTP session is retried at
    once, because the server refused that request; after other failures the tool may have run.
  - All chats share the connection, and so its state (one browser for everyone).
  - Not built: refreshing the tool list when a server changes it, a connection per chat.

## Codemode (added later)

The model calls MCP tools from a script instead of directly: one `codemode` tool runs JavaScript in
QuickJS, as pi and opencode do. It is part of the MCP plugin, not a separate switch: `MCP_ENABLED`
turns both on or off, and codemode holds only MCP tools.

- A tool in `MCP_APPROVE` stays a direct tool and is not reachable from scripts, because the run
  cannot pause for approval in the middle of a script (resuming would run it again from the start).
- Images returned by the tools a script called are attached to its result (opencode's way). pi
  needs the script to call `image()`, which a model has to learn.
- `quickjs-rs` with our own small wrapper, not `langchain-quickjs`: the latter requires
  `deepagents`. A Node subprocess was rejected because it does not isolate the script.
- Cost: approvals, guards and the UI see one `codemode` call, not the calls inside it.

