# Generative UI reference

> Read before editing `backend/src/agent/tools/genui/`, `backend/src/agent/skills/`, `frontend/src/genui/`,
> `frontend/scripts/export-genui-catalog.mjs`, or turning on `GENUI_ENABLED`. Decisions:
> `docs/adr/0009-generative-ui-spec-mode-plugin.md` (spec mode), `docs/adr/0010-sandbox-frame-widgets-and-artifact-panel.md`
> (sandbox frame, widgets, artifact panel) and `docs/adr/0011-load-skill-tool.md` (tool and skill instead of a plugin).

## What exists

| Phase | What | State |
|---|---|---|
| 1 | `render_spec` tool (`agent/tools/genui/`), the `generative-ui` skill, catalog, spec renderer, `ToolResult` component | built |
| 2 | `SandboxFrame` (`frontend/src/genui/SandboxFrame.jsx`) with the isolation settings in `sandboxOptions.js` | built; `WidgetCard` uses it |
| 3 | Widget tools with a fresh-context writer (`build_widget`, `edit_widget`), `GENUI_WIDGETS_ENABLED` | built (ADR 0010 implementation note); no live-model run |
| 4 | Artifact panel for coding mode | not built, needs its own ADR |

## How a turn works

1. `GENUI_ENABLED=true` sets `ENABLED` in `agent/tools/genui/tool.py`, so `discover_tools()` registers `render_spec`, and
   `load_skill` appears because the `generative-ui` skill (`requires_tools: [render_spec]`) is then available. Off means
   neither tool exists and `jsonschema`/`jsonpatch` are not imported (tested). Nothing is added to the system prompt.
2. The model calls `load_skill("generative-ui")` once per conversation (the guide is about 24,000 characters, roughly
   6,000 tokens, so it is a skill and not part of every prompt), then `render_spec(title, patches)`. `render_spec`
   returns an error string until the load is in the thread's messages. `patches` is JSONL, one
   RFC 6902 operation per line, root first.
3. The tool applies the patches onto the earlier spec of the same `title` (found in the thread's `render_spec`
   artifacts, so the tool stays stateless), validates in Python and returns a short text for the model and the full
   spec as the artifact. Errors come back as text with paths; the model repairs with small patches on the same title.
4. The frontend (`toolkit.js`, lazy chunk `RenderSpecCard`) draws the artifact with `SpecRenderer`. While the call
   streams it draws the growing `patches` argument.
5. A `ToolResult { call_id }` element draws the registered card of an earlier tool call, from the thread messages, with
   the tool's own result. The model must use it for XAI output and not retype numbers (faithfulness).
6. A `Button` can send a follow-up with the built-in `sendMessage` action: it appends a user message, which starts a
   new run. `copyText` writes the clipboard. Both run only from a component event, never from a `watch`.

## Widgets (phase 3)

`agent/tools/widget/tool.py` (`ENABLED = genui_widgets_enabled()`, independent of `GENUI_ENABLED`). Each tool makes one
`nostream` model call with `rules.md` (system prompt), the request and the tool results named in `source_call_ids`
(read from the thread by `tool_call_id`, `*_b64` dropped, 12,000 characters each). The result is an HTML fragment (the frame
wants a fragment, not a document): fences and `<html>/<head>/<body>` are stripped; over 200 KB or external resources
(`<script src>`, `<link href>`, `@import`, `fetch`, `XMLHttpRequest`, `WebSocket`) return an error string. The model gets a
short text; the artifact `{title, version, html, source_call_ids}` reaches `WidgetCard` like `render_spec`'s. `edit_widget` sends the
latest HTML of that title plus the change and returns the whole new widget. Both are in `UNGUARDED_TOOLS`. `rules.md` is a plain
file, not a skill. Generated files use LF (`.gitattributes`; `genui:check` also ignores CRLF).

## Changing the catalog (the contract)

`frontend/src/genui/catalog.js` is the one definition. After any change:

```
cd frontend
npm run genui:export      # writes agent/tools/genui/catalog.json and agent/skills/generative-ui/SKILL.md (commit both)
npm run genui:check       # fails when either committed file is stale
```

`catalog.json` carries the component JSON Schemas, the tool description and input schema and the golden validation
cases; `SKILL.md` is the frontmatter, the intro (`SKILL_INTRO` in `catalog.js`) and the generated guide.
`tests/agent/tools/genui/test_validate.py` checks the Python validator against the golden cases computed
by `generative-frame`'s own `validateSpec`; `frontend/tests/genui/specState.test.js` checks the committed file against
the frontend catalog. Add a golden case in the export script when you add a validation rule.

## Gotchas

- The Python validator does not check formulas (`invalid-formula`), unfilled placeholders or `repeat` shapes. The
  renderer shows a placeholder for those.
- `react-langgraph` does not send client tool schemas to the server, so every tool the model may call exists in Python.
  `ToolMessage.artifact` does reach the tool part (`convertLangChainMessages`).
- The vocabulary's tool description names its own `read_me` tool; the export script replaces that sentence with one that
  points at the `generative-ui` skill and `load_skill`.
- Props that are expressions (`{"$state": ...}`, `{"$template": ...}`) are not checked as literals.
- `imageOrigins: []` in `buildGenuiCatalog` allows no image origin: the model picks image URLs, and a rendered image
  sends its URL to that server. Do not widen it without a proxy.
- The vocabulary CSS (`frontend/src/genui/genui.css`) is vendored from `r.assistant-ui.com/base/generative-ui-style.json`
  and converted to plain CSS; `.genui-root` maps its shadcn tokens onto ours. Re-vendor on an upgrade of
  `@assistant-ui/generative-ui`. The default `Diagram` and `Map` draw nothing (the styled versions need
  `beautiful-mermaid` and `leaflet`); a custom rule in `catalog.js` tells the model not to use them. Remove the rule when
  the styled versions are wired in (`styledGenerativeUILibrary` from the registry item `generative-ui`).
- `aui.thread.append(...)` (a property, as `aui.composer` and `aui.message`) is the 0.15 call for a new user message.
- Generated UI is additive: tool cards, Markdown and specs can appear in one answer.

## Security

- A spec runs no model code. The attack surface is the catalog components and the handlers `useSpecHandlers` passes.
- `SandboxFrame` (phase 2) is the only place that renders model-written HTML. Settings: opaque origin (a
  `sandbox="allow-scripts"` frame, no shim domain), CSP with no network, no CDN, no nested frames, no `eval`; the host
  passes no `onCallTool`, `onUpdateModelContext`, `onCopyText` or `onMessage`; links open only after a confirm; a
  widget's prompt goes to the composer for review. Checked in a browser: origin `null`, cookies, storage and the parent
  page blocked, `fetch` refused by the CSP. `tests/genui/sandboxOptions.test.js` pins the settings.
- A widget can still move data out through `sendPrompt` text, opened links and image or script URLs; the confirm and
  composer steps are the guard.
- A `srcdoc` frame inherits the host page's CSP. `index.html` sets none today; a nonce-only `script-src` would block widgets.

## Not verified

- A run against a real model: the tools work through a LangGraph `ToolNode` and the renderer works in a browser with a
  scripted thread, but no live LLM turn was run. Check that the model calls `load_skill` before `render_spec`, fixes
  errors with patches, and uses `ToolResult` for XAI output.
- Docker build of the image (the `genui` extra is gone; `jsonschema` and `jsonpatch` are base dependencies).
- The skill index sits in the `load_skill` description, not the system prompt. If a live model skips it, move the index into
  the system prompt through `TurnPlugins` (ADR 0011).
