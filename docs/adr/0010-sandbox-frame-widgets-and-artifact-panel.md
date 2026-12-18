# 0010. One sandbox frame for model-written HTML: widgets now, artifact panel later

Status: proposed (2026-12-18)

## Context

Spec mode (ADR 0009) covers layouts the catalog can express. Some answers need real code: a
calculator, a simulation, a custom chart, or "render this HTML". Today an HTML request shows a
code block, which is right when the user wants the code and wrong when they want to see it.

We also expect a coding agent (`CODING_ENABLED`, tool `bash`) that writes files, and a side panel
that previews them, like Claude Code artifacts. That panel is a different feature (files, versions,
a layout beside the thread), but it needs the same safe renderer.

What the docs say (checked 2026-12-17):

- LangChain has no recommendation for agent-written UI code. Its "open-ended" tier is HTML
  written by a third party (MCP Apps) and rendered in a sandboxed iframe.
- `generative-frame` renders model HTML in a Safe Content Frame by default: a separate site on a
  hashed subdomain of a public-suffix domain (`scf.auiusercontent.com` unless self-hosted). The
  frame has a CSP that closes `connect-src` and `frame-src`. A widget can still send data out
  through `sendPrompt`, opened links and the URLs of CDN scripts and images. `opaqueOrigin: true`
  renders in a `srcdoc` iframe with `sandbox="allow-scripts"` instead: no shim domain, a `null`
  origin, no storage, weaker process isolation.
- The assistant-ui toolkit shares widget state with the model (`onUpdateModelContext`) and
  adds it to later system prompts, capped at 4,000 characters.
- `react-langgraph` forwards `ToolMessage.artifact` to the frontend, and streams tool arguments
  as they are written.

## Decision

Phase 2 (build now): **one frontend component, `SandboxFrame`**, wraps `generative-frame`
(`createWidget`). Every place that renders model-written HTML uses it, so the isolation settings
exist once. Its settings:

- `opaqueOrigin: true`. The deployment is private and may be offline, so it must not load a
  frame from a third-party domain. Revisit a self-hosted Safe Content Frame if the deployment
  ever serves untrusted users.
- `csp: { cdnOrigins: [], connectOrigins: [], imageOrigins: [], frameOrigins: [], allowEval:
  false }`. No network, no CDN, no `eval`. A widget is self-contained HTML, CSS and JS.
- `onUpdateModelContext`: not passed, and the assistant-ui toolkit's default is not used. A widget
  cannot write into later prompts.
- `onOpenLink`: opens a link only after a confirm in host UI. `onCopyText` and `onCallTool` are not
  passed. `onPrompt` puts the text into the composer for the user to review, not into a run.
- The host page must not set a CSP with a nonce-only `script-src` (a `srcdoc` frame inherits it).
  `index.html` has no CSP today; a test pins the settings object.

Phase 3 (later, behind `GENUI_WIDGETS_ENABLED`, default false): **the widget is written by the
same model, in a tool with a fresh context window.** The main agent calls `build_widget(request,
source_call_ids)`. Python code calls the chat model with only the widget rules, the request and the
referenced tool results read from the thread state, and returns the HTML as the artifact. A
second tool, `edit_widget(title, change)`, does the same with the stored code. Reasons: the widget
rules are long and stay out of the main prompt; HTML stays out of the main history; the data comes
from tool results in state and is not retyped. The call is tagged `nostream` and shows a skeleton
(no live streaming of the code; revisit with custom stream events). The tool's schema is mirrored
from `generative-frame` (`getToolDeclarations`). `preview_widget` is not offered (it needs the
browser).

Phase 4 (later, own ADR when built): **artifact panel for coding mode.** Files written by the
coding agent in its workspace can be opened in a panel beside the thread. HTML renders in
`SandboxFrame`; other files show as source. It needs file versions, a panel layout, and a decision
on who may read the workspace from the browser. It reuses nothing from phase 3 except the frame.

Usage rules (system prompt): Markdown for an answer read once; `render_spec` for structured
content the user scans or acts on; a widget only for calculators, simulations and visuals the
catalog cannot draw; code in a code block when the user asks for the code.

## Consequences

- One reviewed isolation setup for every feature that renders model HTML.
- `opaqueOrigin` means widgets have no storage and share a process with other sandboxed frames.
  This is accepted for the private deployment.
- Widget output cannot be judged for faithfulness by reading a JSON tree, so it stays out of the
  evaluation runs.
- The fresh-context tool costs a second model call per widget and cannot stream the code. If
  latency matters, the fallback is `show_widget`-style output written by the main agent.
- Unread at the time of writing: the `generative-frame` source of the opaque frame. The setting
  names above come from its security page.
