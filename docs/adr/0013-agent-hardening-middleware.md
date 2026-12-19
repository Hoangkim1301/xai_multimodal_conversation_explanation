# 0013. Agent hardening: built-in LangChain middleware behind settings

Status: accepted (2026-12-19)

## Context

The agent runs one tool loop. It has a per-turn model-call cap (`MAX_MODEL_CALLS`, in
`TurnContext.before_model`) and nothing else that bounds it. A failed model call or tool call
fails the turn at once. The context grows with every turn. There is no fallback model.

The installed `langchain` (1.7.0) already ships the middleware for these gaps:
`ModelRetryMiddleware`, `ToolRetryMiddleware`, `ToolCallLimitMiddleware`,
`SummarizationMiddleware` and `ModelFallbackMiddleware`.

## Decision

Use the built-in classes as they are. No new middleware class is written. Each one is enabled
by a setting, with the default in the table below. The settings are read once, when
`build_agent()` runs (`src/agent/nodes.py`, `_hardening_middleware`), from `HardeningConfig`
(`src/config/runtime_config.py`).

- **Retries** (`ModelRetryMiddleware`, `ToolRetryMiddleware`) are on by default with 2 retries.
  The retry predicate skips graph interrupts and the provider's "image not supported" error,
  because `TurnContext` answers that one with a text-only retry. Exhausted retries re-raise
  (`on_failure="error"`), so the existing error paths still apply. `bash` and `task` are never
  retried: a second run would repeat a shell command or start another subagent.
- **Tool-call limit** (`ToolCallLimitMiddleware`) refuses calls past 25 per agent run. It counts
  tool calls. The model-call cap stays in `TurnContext`, so there is no
  `ModelCallLimitMiddleware` (it would duplicate that cap).
- **Summarization** is off. When on, it runs once the history reaches 60000 tokens and keeps the
  newest 20 messages. It summarizes with the chat model from `create_llm()`.
- **Fallback** (`ModelFallbackMiddleware`) is off. When `FALLBACK_MODEL` names a model, it is
  tried after the primary's retries have failed, through the same `create_llm()` endpoint.

Ordering, from the middleware list in `build_agent()`:

1. The model side (summarization, fallback, model retry) goes after `TurnContext` and the inner
   guard layers. `TurnContext` sets the model for the turn, so the fallback and retries act on
   that model.
2. The approval gate stays before `XAIToolGuard`. Gated tools are refused before any retry runs.
3. The tool side (tool retry, tool-call limit) goes after `XAIToolGuard`. Only validated calls
   are retried, and `XAIToolGuard` still converts a final exception into a tool error message.

With every setting off, the list has no hardening middleware. `tests/agent/test_hardening.py`
checks this, the settings-to-middleware mapping, and that a flaky model call and a flaky tool
call are retried.

## Settings

| Setting | Default | Effect |
|---------|---------|--------|
| `HARDEN_MODEL_RETRIES` | `2` | Retries after a failed model call. `0` turns it off. |
| `HARDEN_TOOL_RETRIES` | `2` | Retries after a failed tool call (not `bash`, `task`). `0` turns it off. |
| `HARDEN_TOOL_CALL_LIMIT` | `25` | Tool calls allowed in one agent run; the rest are refused. `0` = no limit. |
| `HARDEN_SUMMARIZE` | `false` | Summarize older messages. |
| `HARDEN_SUMMARIZE_TOKENS` | `60000` | Token count of the history that triggers summarization. |
| `HARDEN_SUMMARIZE_KEEP` | `20` | Newest messages kept verbatim when summarizing. |
| `FALLBACK_MODEL` | empty | Model tried when the primary fails after its retries. Empty = off. |

## Not decided

- Tool selection and the LLM tool emulator are not added.
- The summarizer and the fallback are built once, at startup, from `AGENT_MODEL` and
  `LLM_BASE_URL`. A change saved in the setup window reaches the main model per call, but these
  two only after a restart. The summarizer does not follow the per-turn model that the model
  switcher picks.
- The default tool retry also covers MCP tools, which can have side effects. Whether they belong in
  `NON_RETRYABLE_TOOLS` is open.
- No live LLM run has been made. The retry timing and the fallback behaviour against a real
  provider's errors are unverified.
