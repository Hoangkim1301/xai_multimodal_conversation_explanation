# 0014. Memory plugin: Anthropic's memory-tool commands as our own function tool

Status: accepted (2026-12-19)

## Decision

- A plugin `src/memory/` (ADR 0008) gives the agent one tool, `memory`, with the command set of
  Anthropic's memory tool: `view`, `create`, `str_replace`, `insert`, `delete`, `rename`, all on
  paths under `/memories`. Models are trained on these commands and their result strings.
- Our LLM is gpt-oss behind an OpenAI-compatible API, so the Anthropic `memory_20250818` server
  type is unusable. The tool is an ordinary function tool with the same argument schema.
- Implementation reused, not rebuilt: the `anthropic` SDK's `BetaLocalFilesystemMemoryTool`
  (optional extra `memory`, imported only when the plugin is on). It brings the reference strings,
  path checks (`..`, absolute escapes, backslash, symlinks) and a symlink-safe file layer. We add a
  lock per memory folder (ToolNode runs tools in parallel), a per-write size cap
  (`MEMORY_MAX_FILE_CHARS`) and a view truncation note (`MEMORY_MAX_VIEW_CHARS`).
- Difference from our first plan: `create` refuses an existing file (the SDK's behaviour, also
  the reference one). The tool description says to use `str_replace` or `delete` first.
- Storage: files under `MEMORY_DIR` (absolute, required; the plugin is skipped with a warning when
  unset). `MEMORY_SCOPE=global` (default): one folder shared by every chat, which is what makes
  it long-term. `thread`: one folder per chat thread id.
- Self-improvement is only a rule in the always-on skill text: write a short lesson to
  `/memories/lessons.md` after a user correction or a refused tool call, and read it at the start.
- Security: memory text is model-written and is read back into the prompt, so it is a prompt
  injection path. The skill says it is notes, not user instructions; the tool is unguarded
  (`UNGUARDED_TOOLS`) because it has no model, image or `FunctionSpec`.

## Not built

- Per-user scope: needs authentication (the app has none; global memory is shared by all users).
- Expiry or cleanup, a total size cap, semantic search over memories, a frontend card (the
  generic tool trace shows the calls).
