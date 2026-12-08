# frontend/AGENTS.md — Frontend-Specific Rules

> Frontend coding agent context. Read root `AGENTS.md` first for global rules.

---

## CRITICAL: Documentation Fetching

**Before writing code that touches AssistantUI, @assistant-ui/react-langgraph, or @langchain/langgraph-sdk**, fetch the current docs. These libraries change frequently. See root AGENTS.md for URLs.

---

## Stack

- React 18.3 + Vite 5 + Tailwind CSS
- AssistantUI: `@assistant-ui/react` + `@assistant-ui/react-langgraph` + `@assistant-ui/react-ui`
- LangGraph SDK: `@langchain/langgraph-sdk`

### AssistantUI version constraint (0.14 line)

- Pinned to the **0.14 line**: `@assistant-ui/react` 0.14.29, `react-langgraph` 0.14.29, `react-markdown` 0.14.1 (0.14.8+ peers `@assistant-ui/react@^0.15`), `langgraph-sdk` ^1.12.9.
- **Do not move to `@assistant-ui/react` 0.15.x yet.** `@assistant-ui/react-ui` 0.2.1 (the latest published) still imports `useAssistantRuntime`, which 0.15 no longer exports, so `vite build` fails with `"useAssistantRuntime" is not exported`. Upgrade 0.15 only after `react-ui` publishes a release that supports it, or after `Thread`/`ToolFallback` etc. are replaced by primitives.
- Installs print `ERESOLVE overriding peer dependency` warnings for `react-ui`'s `*` peers. These are expected with the current pins; the build and tests still pass.
- Charts: `react-plotly.js` (for SHAP/LIME plots)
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

Each XAI tool gets a `makeAssistantToolUI` component rendered inside `AssistantRuntimeProvider`:

```jsx
<AssistantRuntimeProvider runtime={runtime}>
  <PredictionCardToolUI />     {/* toolName: "get_prediction" */}
  <LocalExplanationToolUI />   {/* toolName: "get_local_explanation" */}
  {/* ... 9 more */}
  <Thread />
</AssistantRuntimeProvider>
```

**Critical**: Tool UI components must be **siblings** of `<Thread />`, not children. They register themselves globally — the component renders when the matching tool is called.

### Tool UI Component Pattern

```jsx
import { makeAssistantToolUI } from "@assistant-ui/react";

const MyToolUI = makeAssistantToolUI({
  toolName: "tool_function_name",
  render: ({ args, result }) => {
    if (!result) return <Skeleton />;  // ← ALWAYS guard on !result
    return <div>{/* render result */}</div>;
  },
});

export default MyToolUI;
```

- `args` is available immediately (tool call inputs from the LLM)
- `result` arrives after tool execution (may be `undefined` initially)
- **Always show a loading skeleton when `result` is undefined**

### Built-in Markdown, Tool Fallback, Welcome Suggestions

- `components/Chat/MarkdownText.jsx` uses `makeMarkdownText` from `@assistant-ui/react-ui`
  (styled `aui-md-*` classes, copy button on code blocks). Its rules live in
  `@assistant-ui/react-ui/styles/markdown.css`, which `src/index.css` imports. Without
  that import, markdown renders unstyled.
- The `table` override wraps tables in an `overflow-x-auto` box. Without it, a wide
  table widens the whole thread and causes page-level horizontal scroll.
- `components/Chat/ToolFallback.jsx` is registered via
  `assistantMessage.components.ToolFallback`. `AssistantReasoningMessage` renders it
  for tool calls with no registered tool UI (`part.toolUI ?? <ToolFallback/>`). It shows
  name and status only.
- Empty-chat prompts are `welcome.suggestions` on `<Thread>` in `App.jsx`. Each prompt
  should map to an existing tool.
- Reasoning uses the custom `ReasoningDisclosure` in `reasoning.jsx`. Two assistant-ui
  options were checked and rejected for 0.14:
  - The core `ChainOfThoughtPrimitive` groups adjacent tool calls with reasoning, so it
    would hide tool cards when the chain is collapsed. Tool calls stay ungrouped here.
  - The `Reasoning` element (auto-open, duration, shimmer) is only in the 0.15 line.
  Replace `ReasoningDisclosure` with that element when `react-ui` supports 0.15.

### Custom AssistantMessage

`AssistantReasoningMessage` replaces the default to show:
1. Reasoning blocks (`thinking` content from the backend), in the collapsible disclosure
2. One collapsible "Trace" box per turn (on the first assistant message of the turn) holding the reasoning and each tool call's "Tool trace" (arguments, result as JSON), in order; the registered tool cards (from `s.tools.toolUIs`), each with its "Model used for this result" card above it, render right under the trace, above the answer
3. Markdown text content

Registered via: `<Thread components={{ AssistantMessage: AssistantReasoningMessage }} />`

### Reasoning Rendering Pattern

Uses `MessagePrimitive.GroupedParts` with `groupPartByType` to group reasoning into a collapsible section while leaving tool calls in the normal message flow:

- Reasoning is grouped under `"group-chainOfThought"` (collapsible, hidden by default)
- Tool calls are explicitly ungrouped so their registered result cards remain visible by default
- Text parts are ungrouped (always visible)
- Tool calls render their registered `part.toolUI` card in the normal message
  flow; tool cards own their user-facing inputs and results.

The reasoning collapsible lives at `src/components/assistant-ui/reasoning.jsx` — one lightweight JSX component, `ReasoningDisclosure` (no shadcn/ui or lucide-react deps). It uses assistant-ui's `useScrollLock`; the open state is local.

**Collapsible behavior**: reasoning + tool calls are hidden by default. When the user clicks the trigger, they expand inline above the always-visible text response. During streaming (`part.status.type === "running"`), the accordion auto-opens and auto-closes when streaming ends; first manual toggle takes over permanently.

**Running indicator**: assistant-ui 0.14 has no loader in `react-ui`. Use the built-in
`indicator` part from `MessagePrimitive.GroupedParts` (emitted only while the message is running,
default mode `"no-text"`), rendered by `components/Chat/RunningIndicator.jsx`. The custom
`if (part.type !== "text") return null` filter silently hides it, so keep the `indicator` case
above that filter. Before the first assistant message exists, nothing is rendered, so
`PendingRunIndicator` is passed as `Thread` `components.MessagesFooter` in `App.jsx`. It shows
while `thread.isRunning` and the last message is from the user.

**Intermediate assistant text gotcha**: if the backend streams an `AIMessage`
that includes both visible text and a `tool-call`, this component renders that
text immediately and then later renders the post-tool assistant follow-up as a
separate message. That can look like "the agent answered, then reasoned again"
even though it is just two assistant passes in one LangGraph run.

## Data Flow

```
User types query
  → useXAIRuntime() sends via @langchain/langgraph-sdk Client
  → SSE stream from LangGraph Server (port 8123)
  → Stream chunks: messages, updates, custom events
  → Custom events: step (emitted by the backend, not shown)
  → Tool calls matched to makeAssistantToolUI components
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

## Plotly Charts (SHAP/LIME)

- SHAP/LIME data arrives as Plotly figure JSON from the backend
- Deserialize and render with `react-plotly.js`:
  ```jsx
  import Plot from "react-plotly.js";
  <Plot data={result.figure.data} layout={result.figure.layout} />
  ```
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

The model upload modal supports optional CSV training-data upload:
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
  `GET /api/setup/status` (via `services/setupApi.js`) and renders the app only once
  `configured` is true, so `useXAIRuntime()` never runs before a model is set. It retries
  every 3 s while the backend is still starting.
- `LlmSetupForm.jsx` is used full-page (gate) and in a dialog (`LlmSettingsDialog.jsx`, opened
  from the sidebar's "LLM connection" button). Its validation lives in `utils/llmSetup.js`
  (tested in `tests/utils/llmSetup.test.js`).
- The form never displays a saved API key. A blank key field keeps the saved one. If the
  endpoint is unreachable, the save is rejected unless the user picks "Save anyway" (sends
  `skip_check: true`).

## Common Mistakes to Avoid

1. **Forgetting `!result` guard** — Tool UI renders before result arrives, causing crash
2. **Placing tool UI components inside `<Thread>`** — They must be siblings of `<Thread>` inside `AssistantRuntimeProvider`
3. **Using `fetch()` through the LangGraph runtime** — Direct API calls should use `services/api.js`
4. **Importing from wrong AssistantUI package** — `makeAssistantToolUI` is from `@assistant-ui/react`, not `@assistant-ui/react-ui`
5. **Not handling `result` as undefined** — Always show skeleton/loading state
6. **Sending raw Matplotlib to frontend** — Backend must convert to Plotly JSON or base64 PNG first
7. **Updating only the file picker when changing supported extensions** - the
   drag-and-drop handler in `ModelUpload.jsx` has its own validation and must be
   updated too, or dropped files will still be rejected silently.
8. Image `.pt` uploads use a compact metadata card in `MetadataForm.jsx` and
   hide CSV/feature-spec fields. Keep the image-mode copy and the tabular-mode
   form separate so `.pt` uploads do not drag irrelevant inputs along with them.
9. AssistantUI provides pre-built chat/thread/attachment primitives, but this
   model-upload modal is app-specific. Keep the upload card simple and local to
   the app instead of trying to force an AssistantUI component into it.
10. AssistantUI's current docs mark `makeAssistantToolUI` as deprecated in
    favor of toolkit-based tool registration. The app still uses the older
    component-registration pattern, so do not mix a migration to toolkits into
    unrelated UI cleanup tasks.
12. The default `Thread` composer uses the `.aui-composer-root:focus-within`
    border state from `@assistant-ui/react-ui`. If the input looks "selected"
    while typing, neutralize that class in `src/index.css` instead of tweaking
    the `Thread` props or replacing the composer component.
13. Some tool results may arrive as JSON strings or use snake_case / camelCase
    field variants. Normalize tool output before reading display fields so cards
    do not accidentally show fallback values like `N/A` when the backend already
    returned the data.
14. `@assistant-ui/react-ui/styles/index.css` includes the default light and dark
    `--aui-*` token definitions. A project-level class-based toggle only needs to
    add or remove `.dark` on `document.documentElement`; do not duplicate
    AssistantUI's theme variables.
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

### Document RAG UI (`components/Rag/`, optional plugin)

- Loaded only when the backend mounts the RAG routes. `App.jsx` calls `checkRagAvailable()` (`services/api.js`: 404 or non-JSON means off) and then `import("./components/Rag/index.js")`. Never import anything from `components/Rag/` statically from `App.jsx`, the runtime hook or the composer. With RAG off, the Rag chunk is never requested (check the network tab).
- Document attachments use `CompositeAttachmentAdapter` (exported by `@assistant-ui/react` 0.14, not `react-langgraph`) next to the image adapter, passed as `useXAIRuntime({ documentAdapter })`. `add()` uploads with `confirm=false` and fetches the estimate, returning `status: { type: "requires-action", reason: "composer-send" }` (the AssistantUI docs show 0.15 status names). `send()` confirms the job and returns `content: []`: the LangGraph converter flattens attachment `content` into the wire message, so an empty array keeps the file away from the model.
- 0.14 composer API: there is no `composer().removeAttachment(id)` and no `getAttachmentByIndex`. The composer holds one draft, so `aui.composer().clearAttachments()` is the way to drop it. That call runs the adapter's `remove()`, which cancels an unsent job.
- Job state is browser-side in `components/Rag/ragJobs.js` (polls `GET /rag/jobs/{id}`; a reload drops the list, not the server jobs). `search_documents` results are plain text; `parseSearchResult.js` is the only parser.
