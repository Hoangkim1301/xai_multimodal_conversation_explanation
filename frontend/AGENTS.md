# frontend/AGENTS.md — Frontend-Specific Rules

> Frontend coding agent context. Read root `AGENTS.md` first for global rules.

---

## CRITICAL: Documentation Fetching

**Before writing code that touches AssistantUI, @assistant-ui/react-langgraph, or @langchain/langgraph-sdk**, fetch the current docs. These libraries change frequently. See root AGENTS.md for URLs.

---

## Stack

- React 18.3 + Vite 5 + Tailwind CSS 4 (`@tailwindcss/postcss`, config in `src/index.css`; `@tailwindcss/typography` for markdown)
- AssistantUI: `@assistant-ui/react` + `@assistant-ui/react-langgraph` + `@assistant-ui/react-markdown`
- LangGraph SDK: `@langchain/langgraph-sdk`

### AssistantUI versions (0.15 line)

- `@assistant-ui/react` 0.15.x, `react-markdown` 0.14.27+ (it peers `react@^0.15`), `react-langgraph` 0.14.43 (the latest; it has no 0.15 release and depends on `@assistant-ui/core`), `langgraph-sdk` ^1.12.9.
- `@assistant-ui/react-ui` is removed. Tool cards are a plain `defineToolkit` in `src/toolkit.js` (`makeAssistantToolUI` is deprecated).
- Charts: none. Plotly was removed (see "Explanation charts" below)
- No TypeScript, no Redux, no React Router, no Storybook

## AssistantUI Architecture

### Runtime Setup

The runtime is created in `hooks/useLangGraphRuntime.js` via `useXAIRuntime()`:

```
useXAIRuntime()
  → wraps useLangGraphRuntime() from @assistant-ui/react-langgraph
  → adds unstable_threadListAdapter for thread lifecycle
  → intercepts custom events (thread_title, step) from LangGraph stream
  → returns runtime object
```

### Thread List

`unstable_threadListAdapter` manages thread lifecycle:
- `list()` → fetches from LangGraph Server `client.threads.search()`
- `initialize()` → creates new thread or reuses existing UUID
- `rename()`, `delete()` → delegates to LangGraph Server
- `fetch()` → loads thread state for resumption

### Tool UI Registration

Each XAI tool card is a UI-only toolkit entry. `src/toolkit.js` maps the tool name the agent emits to the entry,
and `App.jsx` registers it once with `AuiConfig({ tools: Tools({ toolkit }) })` passed as `config` to
`AssistantRuntimeProvider`. No build plugin is needed (plain toolkit, not `"use generative"`). The RAG plugin adds
`search_documents` through `withRagTool` once its module loads; keep the toolkit identity stable (`useMemo`).

### Tool UI Component Pattern

```jsx
const MyToolUI = {
  type: "backend", // another system (LangGraph) runs the tool; this entry only renders it
  render: ({ args, result }) => {
    if (!result) return <Skeleton />;  // ← ALWAYS guard on !result
    return <div>{/* render result */}</div>;
  },
};

export default MyToolUI; // then add `tool_function_name: MyToolUI` in src/toolkit.js
```

- `args` is available immediately (tool call inputs from the LLM)
- `result` arrives after tool execution (may be `undefined` initially)
- **Always show a loading skeleton when `result` is undefined**

### Chat UI (primitives only)

There is no `@assistant-ui/react-ui` (it does not support 0.15 and was removed). The chat is built from
`@assistant-ui/react` primitives with plain Tailwind, in three files under `components/Chat/`:

- `Thread.jsx`: `ThreadPrimitive` shell, the empty-state first screen (vendored `EmptyState`: greeting, the real composer, then `suggestions`;
  prop from `App.jsx`, each should map to an existing tool), user message, `RunError` (vendored `ErrorState`
  under a failed assistant message), running dots, and the composer in
  `ThreadPrimitive.ViewportFooter` (`Composer` prop, `ChatImageComposer`).
- `AssistantMessage.jsx`: text via `StreamedText` (`elements/streamed-text.tsx`: the vendored `streaming-text` word stream while the part runs, then the `MarkdownText` element; while streaming, markdown syntax and newlines show as raw words until the part completes, and the layout shifts at the end), reasoning through the vendored Reasoning element (grouped with `MessagePrimitive.GroupedParts`), and every tool call as
  `ToolCall`: a collapsed "Tool trace" (arguments and result as JSON), then the "Model used" line and the
  registered `part.toolUI` card below it (hidden when the result is a refusal). Tools with no registered UI
  show only the trace. Copy, Retry, `LLM: ...` and run time sit in an `ActionBarPrimitive` with
  no autohide (copy and regenerate show on every finished message).
- `elements/markdown-text.tsx` (vendored, `npx assistant-ui setup --products elements/markdown-text` pulls the same files from `r.assistant-ui.com/markdown-text.json`; the CLI's registry name has no `elements-` prefix): renders answers with the element's own classes (no `prose`) once a part has settled, and gives every fenced code block a copy button. Two local edits: the copy control is a plain `<button aria-label="Copy">` (not `TooltipIconButton`, so no `radix-ui` or `components/ui`). Images from model text wait for a click unless the host is in `imageOrigins` (we pass none; the backend never emits markdown images). Links have no `text-primary` token here and inherit the text colour.

Removed on purpose: per-turn grouping of consecutive assistant messages into one trace and the
reasoning accordion. `Thread`'s `Messages` children, `AuiIf` and `ActionBarPrimitive`
replace the old `components` props and `ThreadPrimitive.If`. Message editing is back (see below).

### Edit and regenerate (checkpoints)

- Edit and Regenerate are the stock runtime actions. `useXAIRuntime` passes `getCheckpointId`, which makes `useLangGraphRuntime` show the buttons and fork the run. Without it there are no buttons.
- `getCheckpointId(threadId, parentMessages)` calls `client.threads.getHistory` with `limit: 500` and `select: ["values.messages", "checkpoint"]`, then `utils/checkpointLookup.js` picks the newest state whose messages equal the kept prefix (same length, same ids). Message ids come from LangGraph; a user message carries the client-generated id in the run input, and the match assumes LangGraph stores that id (not yet checked against a live server). The id reaches our `stream` as `config.checkpointId`, and `unstable_createLangGraphStream` forwards it. Our wrapper does not touch it.
- The SDK default history page is 10 states, and each turn writes several checkpoints. Keep the limit high enough to reach the target turn in long chats. A limit that is too low returns `null`, and the run then starts without a fork.
- UI: `Thread.jsx` shows `ActionBarPrimitive.Edit` under each user bubble and swaps the bubble for a `ComposerPrimitive` edit composer while `message.composer.isEditing`. Regenerate is the existing `Reload` in `AssistantMessage.jsx`. The edit composer has no attachments (an image on the edited message is not re-shown in it).

### Vendored assistant-ui elements

Elements are copied source, not a package: they are ours to edit and `npm update` never touches them.
Vendored in `src/components/assistant-ui/elements/`: `streaming-text.tsx` (verbatim, with `utils/range.ts` and `range.shared.ts` from registry `elements-range`) and `streamed-text.tsx` (our wrapper, see the `AssistantMessage.jsx` bullet), `logos.tsx` (verbatim from registry `logos`, the page is "Model logos"), `reasoning.tsx` (+ `collapsible-root.tsx`,
`useIsomorphicLayoutEffect.ts`), `surfaces.tsx` (`ghostButton`, used by the icon action row in `AssistantMessage.jsx`),
`empty-state.tsx` (trimmed: the composer part is dropped, Thread.jsx renders the real one) and `error-state.tsx`
(verbatim, standalone `ErrorState` with `title`/`detail`/`retrying`/`onRetry`), with `src/lib/utils.ts` (`cn`) and an `@` alias for `src/`
(`vite.config.js`, `tsconfig.json`). Everything else in `Chat/` is our own JSX on primitives. The element's runtime
wiring is vendored as `reasoning.aui.tsx` (from the registry item `reasoning`): a `ReasoningRoot` that locks the thread scroll during the disclosure animation, and a `Reasoning` part renderer that hides redacted reasoning. `AssistantMessage.jsx` groups with `groupBy` and `MessagePrimitive.GroupedParts`, as the docs' composition does. `markdown-text.tsx` (with `utils/href.ts` and `hooks/use-copy-to-clipboard.ts`) is vendored the same way.
The elements need Tailwind 4 (`duration-(--x)`, `data-open:` variants, `tw-shimmer` peers `tailwindcss >=4`), which is why
the app moved to it. `src/index.css` carries what they assume: `tw-shimmer`, `tw-animate-css`, the `data-open` and
`data-closed` variants, the `collapsible-*` keyframes and `--animate-*`.

- Registry names: the JSON for the element `empty-state` is `r.assistant-ui.com/elements-empty-state.json` (the
  `elements-` prefix is for elements; `attachment` and `follow-up-suggestions` have no prefix). `r.assistant-ui.com/registry.json`
  lists every name. The element pages at `www.assistant-ui.com/elements/<name>` (or the `.md` URL) show the runtime wiring.
- Elements evaluated and not vendored (keep this list so no one re-evaluates them blindly):
  - `scroll-anchor`: a timer-driven demo that appends fixed messages. The viewport's `autoScroll` already
    follows streaming output (default on, `useThreadViewportAutoScroll`), so it is not used.
  - `follow-up-suggestions` / `s.thread.suggestions`: only the core `SuggestionAdapter` feeds it; `react-langgraph`
    never sets suggestions, so the row would stay empty. Would need a backend that emits follow-ups first.
  - `attachment` (the shadcn tile kit): needs `dialog`/`tooltip`/`avatar`. Not vendored. `ChatImageComposer` instead
    uses the primitives the docs' composer-attachments page shows (`ComposerPrimitive.Attachments`,
    `AttachmentPrimitive.Name/Remove`, `AddAttachment`, `AttachmentDropzone`) with `paper`/`field`/`ghostButton`/`inkButton`
    from `surfaces.tsx`, laid out as the composer element's bar (input on top, toolbar below: attach left; model pill,
    send or stop right). The registry `composer.tsx` is presentational only (no runtime wiring), so it was not vendored.
    Several files can now stage at once (old code kept one draft); a wrong-type drop is
    rejected by the adapter's `add` with no message shown.
  - `stopped-run`: its cursor is always drawn while mounted (it would look like a live stream after Stop), and
    `Continue` is `reload()`, which restarts the turn rather than resuming the text. Stop already keeps the partial
    answer and Regenerate sits in the action bar.
- Install gotcha: `npx shadcn add https://r.assistant-ui.com/<name>.json` puts files flat in `src/components`, breaks
  the `@/components/assistant-ui/...` imports, installs a wrong npm package named `cn` (the real ones are `clsx` and
  `tailwind-merge`) and adds shadcn `button`/`tooltip`. Fetch the JSON from `r.assistant-ui.com/<name>.json`, place the
  files by hand and keep only what is needed.
- Tailwind 4 border default is `currentcolor`; `index.css` sets the base border color to `--border`.
- The registry names are prefixed: `https://r.assistant-ui.com/elements-<name>.json` (e.g. `elements-tool-call`).
- `elements/tool-call.tsx` is vendored and edited locally: the query chip renders only when `query` is set,
  and request/result are `pre` blocks so JSON keeps its whitespace. `AssistantMessage.jsx` imports it as
  `ToolCallTrace` because the local wrapper is also named `ToolCall`.
- Skipped on purpose: `typing-indicator` (62 lines for the same three dots; its runtime slot is `Thread`'s
  `components.Indicator`, which our custom `Thread` does not use) and `message-branches` (`MessageBranches`
  renders the variant text itself, so it cannot wrap `BranchPickerPrimitive`).

- Registry thread-list is standalone only: `r.assistant-ui.com/elements-thread-list.json` ships the
  prop-driven `thread-list.tsx` (150 lines, "Today" label hardcoded). The runtime variant the docs show
  (`thread-list.aui`, no props) is not in that registry, so it cannot be vendored from there. Our
  `ConversationList.jsx` (30 lines, `ThreadListPrimitive` on the LangGraph runtime) stays. Skipped: a
  wrapper would map `s.threads` into props and wire rename/delete back to the runtime, and our
  `threadListAdapter` has no `lastMessageAt` (no grouping) and a no-op `archive` that the element's
  Archive action would expose.
- Registry model-selector is about 920 lines (`model-selector.tsx` 242, `.shared.tsx` 411,
  `utils/model-selection.ts` 270) plus shadcn `popover` and `command` (cmdk). It is a per-request model
  picker that registers `config.modelName` through `modelContext`. Our `LlmSwitcher.jsx` (121 lines) is a
  cluster-wide model switch: `window.confirm`, a loading state while the GPU model reloads, polling and
  a `selectLlm` call. The element's search and reasoning-effort rows are unused, so it is skipped.

- Registry dependencies: `elements-spec-sheet`, `elements-score-breakdown` and `elements-chart` pull in `elements-surfaces` and `elements-range` (`utils/range.ts` + `range.shared.ts`). `elements-image-gallery` also needs `elements-href` and the shadcn `dialog`; `elements-data-table` needs `elements-href`; `elements-comparison-card` needs `lucide-react`.
- Explanation cards evaluated for Elements (2026-12-15) and skipped: spec-sheet for Data/Model/Output info (about 135 vendored lines with range helpers vs about 45 removed, and the rows layout would change the look); score-breakdown for PerformanceMetrics (its verdict and total/outOf model does not fit independent metrics); comparison-card for WhyNot/HowToStill (the features are value-plus-SHAP lists, not a yes/no trait matrix); data-table for CounterfactualTable (682 vendored lines against 426 custom); image-gallery for Grad-CAM (one image per card, plus a dialog dependency); chart (a 300x88 SVG series chart; SHAP/LIME stay on Plotly). Re-check only if a card gains a shape one of these fits.

- `elements/mermaid-diagram.tsx` (registry `elements-mermaid-diagram`, npm dep `beautiful-mermaid`) and
  `mermaid-diagram.aui.tsx` (registry `mermaid-diagram`) are vendored verbatim (colors come from the shadcn tokens above). `markdown-text.tsx` makes it the default
  `componentsByLanguage` (`mermaid`), so a fenced ```mermaid block in a settled answer renders as an SVG diagram
  (flowchart, sequence, class, state, ER, XY chart only; other types show the raw source). Streaming text is plain words, so
  the diagram appears when the part ends. The system prompt does not ask the model to emit mermaid yet.

### Context ring (`elements/composer-context.tsx`, `Chat/ContextRing.jsx`)

- Vendored from the registry's `composer.tsx` (`ComposerContext`) and trimmed: it takes `usage` (`tokens`, `system`, `tools`, `messages`, in tokens, not thousands) and `total`. It sits in `ChatImageComposer` next to `ModelPicker`. Hover shows system prompt, tools and messages; a row with 0 is hidden (chats from before the split existed show messages only), and system and tools carry a `~` because they are estimates.
- The server reports one total per call, so the split is made in the backend: `with_context_split` (`agent/middleware.py`, called by `TurnContext`) puts `additional_kwargs["context_split"] = {system, tools}` on each reply, estimated at four characters per token from the system prompt text and the bound tool schemas. Messages = reported total minus those two (`latestUsage` also cuts them so they never exceed the total). The split exists only on the finished message (`updates` and loaded state), not on streamed chunks, so `recordContextTokens` merges instead of replacing.
- Used = `usage_metadata.total_tokens` of the newest AI message that has one (a call's prompt plus answer is the whole conversation so far; never sum calls, the history repeats in each). The stream wrapper and `load` in `useLangGraphRuntime.js` record `[messageId, { tokens, system?, tools? }]` in `lib/contextUsage.js`; pure parsing is in `utils/messageUsage.js` (tested). `convertLangChainMessages` drops `usage_metadata`, so the runtime's own messages cannot be used. Keyed by message id: new chats, thread switches and edits need no reset.
- Window = `LLM_CONTEXT_WINDOW` (default 256k), from `GET /api/health` `context_window` through `fetchContextWindow()`. The OpenAI-compatible server is not asked: `/v1/models` does not report it in general (vLLM adds `max_model_len`, not every server does).
- It needs the backend to ask for streaming usage: `create_llm()` sets `stream_usage=True`, because `ChatOpenAI` enables it only for the official OpenAI URL. A server that ignores `stream_options.include_usage` leaves the ring at 0.

### 0.15 API gotchas

- `aui.composer` is a property: `aui.composer.clearAttachments()`, not `aui.composer()`. A call-style
  use passes the build and throws in the browser. Check `useAui()` users after each upgrade.
- Use `useAuiState((s) => ...)` (`s.message.id`, `s.thread.isRunning`, `s.composer.attachments`),
  not `useMessage` or the old `useThread`/`useComposer` hooks.
- `ThreadPrimitive.If`, `.Empty` and `MessagePrimitive.If` are deprecated: use `AuiIf`.


**Intermediate assistant text gotcha**: if the backend streams an `AIMessage`
that includes both visible text and a `tool-call`, this component renders that
text immediately and then later renders the post-tool assistant follow-up as a
separate message. That can look like "the agent answered, then reasoned again"
even though it is just two assistant passes in one LangGraph run.

### Colors

Colors are the shadcn tokens the assistant-ui elements use: `background`, `foreground`, `card`, `popover`, `muted` (a fill), `muted-foreground` (secondary text), `border` and `input`. They are full colors in `src/index.css` (`:root` and `.dark`, Tailwind gray scale) and mapped to Tailwind with `@theme inline`. Use them for neutral text, backgrounds and borders; accent colors (red/amber/blue/green/sky/slate) stay literal with their own `dark:` variant because they carry meaning. The old role tokens (`strong`, `body`, `soft`, `faint`, `surface`, `page`, `canvas`, `line` ...) were removed on 2026-12-17: never reintroduce a `--surface` or `--line` variable, because `beautiful-mermaid` reads those names from the page.

## Data Flow

```
User types query
  → useXAIRuntime() sends via @langchain/langgraph-sdk Client
  → SSE stream from LangGraph Server (port 8123)
  → Stream chunks: messages, updates, custom events
  → Custom events: step (emitted by the backend, not shown)
  → Tool calls matched to toolkit entries (`src/toolkit.js`)
  → Tool results rendered as cards/charts in chat
```

### Title Generation

Title generation uses the standard `RemoteThreadListAdapter.generateTitle` pattern.
After the first run completes, AssistantUI automatically calls `generateTitle(remoteId, messages)`.

The adapter calls `POST /api/title` (FastAPI endpoint on port 8001) which generates
the title via LLM. The title is returned as an `AssistantStream` via `createAssistantStream`
(from `assistant-stream`), which AssistantUI uses to update the sidebar thread name.

The title is also persisted to LangGraph thread metadata via `client.threads.update()`
so it survives page refreshes (read by `adapter.list()` on mount).

## Explanation charts

- No chart library. The backend sends plain JSON for tabular SHAP/LIME and global importance (no
  `plot_json`, no Plotly figure), and the cards draw bars from the result fields
  (`feature_importances`, `top_features`). Do not add `react-plotly.js` back without a reason.
- The `LocalExplanation.jsx` component handles all three modalities (SHAP, Grad-CAM, text) in one unified view

## Grad-CAM Images

- Base64-encoded PNG from backend (both `overlay_b64` and `heatmap_b64` may be present)
- Render as: `<img src={`data:image/png;base64,${result.overlay_b64 || result.heatmap_b64}`} />`
- Always include `alt` text and `maxHeight` style to prevent layout overflow

## API Calls (Non-LangGraph)

All direct API calls go through `services/api.js`:
- Health check, model upload, model CRUD, instance upload
- Uses standard `fetch()` — NOT through the LangGraph runtime
- Vite proxy: `/api/*` → `http://localhost:8001/*`

### Training-Data Upload Flow

The Models settings tab supports optional CSV training-data upload:
1. `CsvUpload.jsx` provides a drag-drop zone for `.csv`/`.txt` files (mirrors `ModelUpload.jsx`)
2. Dropping/selecting a CSV auto-parses it (reuses `MetadataForm.jsx` parsing logic) to prefill `featuresRaw` and `targetClasses`
3. On submit: model uploads first (`POST /upload`), then CSV uploads (`POST /upload/training-data`) with the returned `model_id`
4. If CSV upload fails after model success: error is shown, form state is preserved, model remains registered
5. The existing "Import from CSV" button is preserved as a lightweight metadata-prefill path (no training-data upload)

### Text Model Upload Gotcha

- Text-model smoke tests do not require fake tabular `feature_specs`. `DatasetMetadata.feature_specs` defaults to an empty list, so the upload form can submit an empty Features field for text models as long as `datasetName` is filled in and `targetClasses` are provided when useful.

## Agent Run Duration

- The stream wrapper in `useLangGraphRuntime.js` times each run from the send
  call to the end of the stream (including tool execution) and stores it with
  `setRunDuration(messageId, ms)` in `lib/runDuration.js`. The ID is the LangGraph
  message ID of the run's last assistant message.
- `AssistantMessageActions` renders "Took 4.2 s" next to `LLM: …`. Format with
  `utils/formatDuration.js`. Values persist in `localStorage` (capped at 500
  entries), so historical messages keep their time after a refresh.
- Do not use `useMessageTiming()` from `@assistant-ui/react` for this. Its
  `metadata.timing` only spans from when the final message first appears, so it
  leaves out tool execution time and shows a misleadingly short duration on
  tool-using answers.

## First-Run LLM Setup

- `main.jsx` wraps `<App />` in `components/Setup/SetupGate.jsx`. The gate calls
  `GET /api/setup/status` (via `services/setupApi.js`), renders the app as soon as the
  backend answers, and passes `configured` down through `useSetup()`
  (`Setup/setupContext.js`). It reloads after every save and retries every 3 s while the
  backend is still starting.
- While not configured, `App.jsx` shows the app locked: chat area and conversation list are
  `inert` (React 18 needs `inert=""`, not a boolean), `ModelPicker` is hidden, and the settings
  window starts open on its Connections tab. It can be closed; a click on the locked chat area or
  the sidebar's "Settings" button reopens it. The app is mounted before setup, so anything read
  once from the configured model must also refetch on `onLlmSetupSaved`.
- The chat model is chosen in the composer, not in the connection form: `Chat/ModelPicker.jsx` (vendored
  `elements/composer-model.tsx`, trimmed from the registry's `elements-composer`; it takes an `icon` slot) lists `GET /api/setup/models`
  (the server's `/models`, re-read each time the menu opens). The choice lives in `lib/selectedLlm.js`
  (localStorage `simxai.llmModel`) and `withThreadContext()` sends it as `llm_model` on every run, so it can
  change mid-chat; the backend reads `XAIContext.llm_model` in `TurnContext`. Until the user picks one the key is
  left out and the backend's configured model runs. Title generation and tool-side LLM calls still use the
  configured model, and the cluster `LlmSwitcher` (Connections tab) is a separate GPU switch that stays.
- All settings live in one window, `Settings/SettingsDialog.jsx`, opened by the only sidebar
  button. Tabs are listed in `App.jsx` (`settingsTabs`): Connections, Models, Features, Documents (RAG on
  only), General. Add new settings there, not as new sidebar buttons. Models and Documents are
  disabled until configured. Enabled tabs use `forceMount`, because Radix unmounts hidden
  content and a half-filled upload form would be lost. Tabs come from the registry
  (`components/ui/tabs.tsx`, vertical). The kit's Dialog and Switch exist for Base UI only, so the
  dialog uses the `radix-ui` primitive directly and `components/ui/switch.tsx` is our Radix port.
  A setting with one control goes in a `Settings/SettingRow.jsx`.
  `Settings/ModelOptions.jsx` (Connections tab) saves each control on change through
  `savePreferences()`, which also drops the cached `/api/health` answer.
- The Models tab (`Settings/ModelsPanel.jsx`) shows the list and, behind "Add model", the upload
  form; both stay mounted. The list has a select box (bulk actions, only on rows the filter shows)
  and a switch (model scope) per row. Built to stay usable with 100+ models; its pure logic is in
  `utils/modelList.js`. Not done: the agent still gets every switched-on model in its system
  prompt (about 11k tokens for 100), there is no bulk upload, and the list is not virtualised.
- The cluster model status is polled in `hooks/useClusterLlm.js`, called by `App.jsx`. Keep it
  there: the chat stays blocked during a model switch also when the window is closed.
- `LlmSetupForm.jsx` is used by first run and later changes (`Settings/ConnectionPanel.jsx`).
  Its validation lives in `utils/llmSetup.js` (tested in `tests/utils/llmSetup.test.js`).
- The form never displays a saved API key. A blank key field keeps the saved one. If the
  endpoint is unreachable, the save is rejected unless the user picks "Save anyway" (sends
  `skip_check: true`).

## Common Mistakes to Avoid

1. **Forgetting `!result` guard** — Tool UI renders before result arrives, causing crash
2. **Placing tool UI components inside `<Thread>`** — They must be siblings of `<Thread>` inside `AssistantRuntimeProvider`
3. **Using `fetch()` through the LangGraph runtime** — Direct API calls should use `services/api.js`
4. **Importing from wrong AssistantUI package** — `defineToolkit`, `Tools` and all primitives come from `@assistant-ui/react`; markdown from `@assistant-ui/react-markdown`
5. **Not handling `result` as undefined** — Always show skeleton/loading state
6. **Sending raw Matplotlib to frontend** — Backend must convert to base64 PNG or plain JSON first
7. **Updating only the file picker when changing supported extensions** - the
   drag-and-drop handler in `ModelUpload.jsx` has its own validation and must be
   updated too, or dropped files will still be rejected silently.
8. Image `.pt` uploads use a compact metadata card in `MetadataForm.jsx` and
   hide CSV/feature-spec fields. Keep the image-mode copy and the tabular-mode
   form separate so `.pt` uploads do not drag irrelevant inputs along with them.
9. AssistantUI provides pre-built chat/thread/attachment primitives, but this
   model-upload modal is app-specific. Keep the upload card simple and local to
   the app instead of trying to force an AssistantUI component into it.
10. Tool cards use the toolkit API (`src/toolkit.js`). The toolkit key must equal the tool name the agent emits, or the card does not render.
13. Some tool results may arrive as JSON strings or use snake_case / camelCase
    field variants. Normalize tool output before reading display fields so cards
    do not accidentally show fallback values like `N/A` when the backend already
    returned the data.
14. Dark mode is class-based: toggle `.dark` on `document.documentElement` (Tailwind `dark:` classes).
15. `LocalExplanation.jsx` renders separate Grad-CAM, text, and tabular card
    views. Layout or theme changes must be applied to all three views, and
    `args.instance` must be passed explicitly when rendering shared
    input-feature content.
16. On Windows, `npm ci` may fail with `EPERM` if a running Vite process still
    holds `node_modules/@esbuild/win32-x64/esbuild.exe`. Stop the dev server
    before reinstalling, or run the clean-install check in an isolated folder.
17. The frontend test command uses explicit directory globs. When adding tests
    outside `src/utils`, `tests/utils`, or `tests/components/Explanation`, add
    the new directory to `package.json` so `npm test` executes it in CI.
18. `useLangGraphRuntime()` only gives the runtime an `onCancel` when
    `unstable_allowCancellation: true` is passed. Without it the composer's
    `ComposerPrimitive.Cancel` (Stop) button silently does nothing. Keep the flag in
    `useXAIRuntime()`. The abort signal reaches the SDK stream, and `onDisconnect: "cancel"`
    (the default in `unstable_createLangGraphStream`) cancels the server-side run.
### Image Model Metadata

- The model upload form has an explicit image-classifier mode so `.pkl` image classifiers can provide the same contract as `.pt` models. Image mode collects target height/width, color mode, padding value, and optional channel normalization; dimensions are serialized as `[height, width]`.
- Image result cards share `PreprocessingNotice` and prefer `original_overlay_b64` when the backend projects an explanation back to source-image coordinates. They must still label model-input-space visuals when projection is unavailable.

### Model availability (agent scope)

- `components/Upload/ModelList.jsx` has an All / None control and a checkbox per model. The choice is
  a user preference in `lib/modelScope.js` (localStorage `simxai.availableModelIds`; `null` = all,
  `[]` = none, else the ID list; pure helpers in `utils/modelScope.js`). The list edits a draft for
  NEW chats: the user chooses before a chat's first message, and `scopeForThread()` saves the draft
  for that chat on its first run (localStorage `simxai.threadModelScopes`). Later edits never change
  an existing chat (accepted simplification). `withThreadContext()` sends the chat's scope as
  `available_model_ids` (key omitted for `null`); the backend limits the agent's catalog to it.

### Persistent Per-Chat Image Attachment

- The image attachment is chat state, not an AssistantUI message attachment: use
  `ChatImageComposer` and the backend thread attachment endpoints so it survives
  reloads and is not cleared after sending a message.
- Before uploading from a new chat, call `aui.threadListItem().initialize()` and
  upload against the returned `remoteId`. The stream wrapper must pass that same
  ID as the run `context` (`{ thread_id }`, added by `withThreadContext()` in
  `src/utils/threadContextClient.js`, because `unstable_createLangGraphStream` forwards
  only `config`, never `context`); never pass an `instance_id` from the browser into
  tool calls. Do not also set `runConfig.configurable`: LangGraph Server answers 400
  "Cannot specify both configurable and context".
- Thread deletion is ordered: delete the backend attachment first, then the
  LangGraph thread. Propagate cleanup errors so the chat is retained when the
  attachment cannot be safely removed.
- The frontend upload form keeps inspected values editable and gives CSV-derived feature/target metadata precedence over automatic suggestions. It must call the backend inspection endpoint rather than deserialize model files in the browser.

### Interrupts and tool approvals (docs/adr/0012)

- `useXAIRuntime` `load` returns `interrupts` from `state.tasks`; `unstable_createLangGraphStream` already forwards `config.command`, so resumes work through our stream wrapper.
- A `HumanInTheLoopMiddleware` review (MCP tools in `MCP_APPROVE`) arrives as `part.approval` on the tool-call part; `ToolCall` in `AssistantMessage.jsx` shows Allow/Deny via `part.respondToApproval`. Our own `ToolCall` replaces the stock `ToolFallback`, so approvals must be rendered there.
- `InterruptPrompt.jsx` answers only the L2T bash confirm (`{type: "approval_request"}`, resume `{decision}`); other interrupts (MCP elicitation) are not shown, the backend declines elicitation.

### Generative UI (`src/genui/`, backend tool `render_spec`, `GENUI_ENABLED`)

- `catalog.js` is the one catalog definition (the 35 default components plus `ToolResult`). After a change run `npm run genui:export` and commit `backend/src/agent/tools/genui/catalog.json` and `backend/src/agent/skills/generative-ui/SKILL.md` (the guide, loaded by the agent with `load_skill`); `npm run genui:check` and `tests/genui/specState.test.js` fail when they are stale. Keep `catalog.js` free of JSX (Node imports it).
- `toolkit.js` registers `render_spec` with a lazy `import("./genui/RenderSpecCard")`: the renderer, `generative-frame` and the vocabulary CSS are a separate chunk (about 200 kB) requested only on the first `render_spec`. Never import `src/genui/` statically from `App.jsx`, the runtime hook or `toolkit.js`.
- `RenderSpecCard.jsx` draws `artifact.spec` (from `ToolMessage.artifact`) and, while the call streams, the growing `args.patches` (`specState.js`, pure and tested). `ToolResultElement.jsx` draws the registered tool card of an earlier call found in `s.thread.messages`.
- `SandboxFrame.jsx` is the only component that may render model-written HTML. Its settings live in `sandboxOptions.js` (opaque origin, closed CSP, no `onCallTool`/`onUpdateModelContext`/`onCopyText`, confirmed links); change them only with ADR 0010 in view, and keep `tests/genui/sandboxOptions.test.js` green. `WidgetCard.jsx` (tools `build_widget`, `edit_widget`; lazy in `toolkit.js`; helper `widgetState.js`) renders `artifact.html` through it, with a skeleton while the tool runs.
- `genui.css` is vendored and converted from the registry (`generative-ui-style.json`); `.genui-root` maps its tokens onto ours.

### Document RAG UI (`components/Rag/`, optional plugin)

- Loaded only when the backend mounts the RAG routes. `App.jsx` calls `checkRagAvailable()` (`services/api.js`: 404 or non-JSON means off) and then `import("./components/Rag/index.js")`. Never import anything from `components/Rag/` statically from `App.jsx`, the runtime hook or the composer. With RAG off, the Rag chunk is never requested (check the network tab).
- Document attachments use `CompositeAttachmentAdapter` (exported by `@assistant-ui/react` 0.14, not `react-langgraph`) next to the image adapter, passed as `useXAIRuntime({ documentAdapter })`. `add()` uploads with `confirm=false` and fetches the estimate, returning `status: { type: "requires-action", reason: "composer-send" }` (the AssistantUI docs show 0.15 status names). `send()` confirms the job and returns `content: []`: the LangGraph converter flattens attachment `content` into the wire message, so an empty array keeps the file away from the model.
- 0.14 composer API: there is no `composer().removeAttachment(id)` and no `getAttachmentByIndex`. The composer holds one draft, so `aui.composer().clearAttachments()` is the way to drop it. That call runs the adapter's `remove()`, which cancels an unsent job.
- Job state is browser-side in `components/Rag/ragJobs.js` (polls `GET /rag/jobs/{id}`; a reload drops the list, not the server jobs). `search_documents` results are plain text; `parseSearchResult.js` is the only parser.

## Factory dashboard (`components/Factory/`, optional plugin)

- A page next to the chat over the `data_pipeline` export, not a chat tool. `App.jsx` calls `checkFactoryAvailable()` (`GET /api/factory/status`, 404 means off) and then imports `components/Factory/index.js`; never import that folder statically. The chat stays mounted (hidden) while the page is shown.
- Three pages in `FactoryDashboard.jsx`: `PlatformPage` (first), `OperationsPage`, `ModelPage`. A URL ending in `#factory` opens the dashboard directly, also without a language model.
- Operations reads `/api/factory/overview` and `/maintenance` (`line`, `days`; computed in `backend/src/factory/data.py`, not in the browser). The other two read `/pipeline`, the `pipeline_report.json` written by `data_pipeline/factory_pipeline/report.py`: dbt SQL, columns and row counts come from the real project. Only the texts in `flow.js` and the agent steps in `ModelPage.jsx` are written by hand, so change them with the pipeline.
- `partial_days` marks a month the range covers only in part; charts draw it paler. `signals` compares a flagged machine with the others and is not a model explanation.
- Tables are assistant-ui vocabulary nodes drawn by `Vocab.jsx` with `renderGenerativeUI`; no model is involved. Status words use `Badge` from `Vocab.jsx`; pages switch with `ui/tabs.tsx`. The flow map, star schema, `MachineTable` (needs buttons) and all charts are custom HTML/SVG.
- "Alerts sent to maintenance" reads `/api/factory/alerts`: two status files written by the pipeline's RabbitMQ publisher and consumer (`data_pipeline/docs/rabbitmq-plan.md`). The consumer counts as running when its file is under a minute old.
- "Ask why" opens a new chat and appends a message that carries the machine's input row (`question.js`), so it needs the factory model uploaded (matched by name) but no MCP.

## Per-message model name

The "LLM: ..." line comes from the message itself (`additional_kwargs.llm_model`, set in
`with_context_split`; fallback `response_metadata.model_name`), stored by id in
`lib/messageModel.js`. Never render it from the current picker or `/api/health`: that renames
older answers.
