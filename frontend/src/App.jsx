import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { AssistantRuntimeProvider, AuiConfig, Tools } from "@assistant-ui/react";
import Thread from "./components/Chat/Thread";
import ConversationList from "./components/Chat/ConversationList";
import LlmSwitcher from "./components/Chat/LlmSwitcher";
import ModelUpload from "./components/Upload/ModelUpload";
import CsvUpload from "./components/Upload/CsvUpload";
import MetadataForm from "./components/Upload/MetadataForm";
import ModelList from "./components/Upload/ModelList";
import ChatImageComposer from "./components/Instance/ChatImageComposer";
import LlmSettingsDialog from "./components/Setup/LlmSettingsDialog";
import { useSetup } from "./components/Setup/setupContext";
import { toolkit, withRagTool } from "./toolkit";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";
import { checkRagAvailable, supportsThinkingToggle } from "./services/api";
import { onLlmSetupSaved } from "./services/setupApi";

// Scenario generator test UI (plugin, off by default). With the flag unset the chunk is never
// requested: the lazy import is only reached when the button exists.
const SCENARIO_GEN_ENABLED = import.meta.env.VITE_SCENARIO_GEN_ENABLED === "true";
const ScenarioGenPanel = SCENARIO_GEN_ENABLED
  ? lazy(() => import("./plugins/scenario-gen/ScenarioGenPanel.jsx"))
  : null;

const THINKING_STORAGE_KEY = "xai-thinking-enabled";
const THEME_STORAGE_KEY = "xai-theme";

// Empty-chat prompts. Each maps to a tool the agent already has.
const WELCOME_SUGGESTIONS = [
  { text: "What models are available?", prompt: "What models are available?" },
  {
    text: "Show a model's performance",
    prompt: "Show the performance metrics of the sentiment model.",
  },
  {
    text: "What data was a model trained on?",
    prompt: "What data was the heart-risk model trained on?",
  },
];

function getInitialTheme() {
  const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
  return savedTheme === "dark" ? "dark" : "light";
}

export default function App() {
  // Runtime lives at the top level so AssistantRuntimeProvider wraps
  // both the sidebar (ConversationList) and the chat area. This lets
  // ConversationList use useThreadListNew / useThreadListItemTrigger.
  const [canToggleThinking, setCanToggleThinking] = useState(false);
  const [thinkingEnabled, setThinkingEnabled] = useState(
    () => window.localStorage.getItem(THINKING_STORAGE_KEY) !== "false",
  );
  // Document RAG UI: a separate chunk, loaded only when the backend mounts the RAG routes.
  // With RAG off nothing from components/Rag is imported or rendered.
  const [ragModule, setRagModule] = useState(null);
  const ragDocumentAdapter = useMemo(
    () => ragModule?.createDocumentAttachmentAdapter() ?? null,
    [ragModule],
  );
  const runtime = useXAIRuntime({ documentAdapter: ragDocumentAdapter });
  const ThreadComposer = useMemo(() => {
    if (!ragModule) return ChatImageComposer;
    return function RagThreadComposer(props) {
      return (
        <ChatImageComposer {...props} DocumentChip={ragModule.DocumentDraftChip} />
      );
    };
  }, [ragModule]);

  useEffect(() => {
    const controller = new AbortController();
    checkRagAvailable(controller.signal)
      .then((enabled) => (enabled ? import("./components/Rag/index.js") : null))
      .then((loaded) => {
        if (loaded && !controller.signal.aborted) setRagModule(loaded);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  const [llmStatus, setLlmStatus] = useState(null);
  const llmBusy = llmStatus?.state === "loading";
  const activeLlm = llmStatus?.active ?? null;

  const [setupSaves, setSetupSaves] = useState(0);
  useEffect(() => onLlmSetupSaved(() => setSetupSaves((count) => count + 1)), []);

  // Re-check after every model switch: only some models support the toggle.
  useEffect(() => {
    if (llmBusy) return undefined;
    const controller = new AbortController();
    supportsThinkingToggle(controller.signal)
      .then((supported) => {
        if (!controller.signal.aborted) setCanToggleThinking(supported);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [activeLlm, llmBusy, setupSaves]);

  const [theme, setTheme] = useState(getInitialTheme);
  const [modelPanelOpen, setModelPanelOpen] = useState(false);
  // Without a saved connection the app is visible but locked, and the setup window starts open.
  const { configured } = useSetup();
  const needsSetup = !configured;
  const locked = needsSetup ? "" : undefined; // value for the `inert` attribute
  const [llmDialogOpen, setLlmDialogOpen] = useState(needsSetup);
  const [scenarioGenOpen, setScenarioGenOpen] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [imageModelMode, setImageModelMode] = useState(false);
  const [csvFile, setCsvFile] = useState(null);
  const [modelRefresh, setModelRefresh] = useState(0);
  const isImageModel = imageModelMode;

  useEffect(() => {
    setImageModelMode(selectedFile?.name?.toLowerCase().endsWith(".pt") ?? false);
  }, [selectedFile]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  function toggleTheme() {
    setTheme((currentTheme) => (currentTheme === "dark" ? "light" : "dark"));
  }

  function handleUploadSuccess() {
    setSelectedFile(null);
    setImageModelMode(false);
    setCsvFile(null);
    setModelRefresh((n) => n + 1);
  }

  const activeToolkit = useMemo(() => (ragModule ? withRagTool(toolkit, ragModule.SearchDocumentsToolUI) : toolkit), [ragModule]);
  const config = AuiConfig({ tools: Tools({ toolkit: activeToolkit }) });

  const handleCsvFileClear = useCallback(() => setCsvFile(null), []);

  return (
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <div className="flex h-screen overflow-hidden bg-muted">
        {/* ── Left Sidebar: Conversations ── */}
        <aside className="w-60 shrink-0 flex flex-col border-r border-gray-200 bg-card dark:border-gray-800">
          {/* Header */}
          <div className="flex items-start justify-between gap-3 border-b border-border/50 p-4">
            <div>
              <h1 className="text-sm font-bold text-foreground">XAI Agent</h1>
              <p className="text-xs text-muted-foreground/70">Conversational Explainability</p>
            </div>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={theme === "dark"}
              className="rounded-md p-1.5 text-muted-foreground transition-colors hover:bg-muted hover:text-gray-700 focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-blue-500 dark:hover:text-gray-200"
            >
              <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span>
            </button>
          </div>

          {/* Conversation list (includes "New Chat" button) */}
          <div className={`flex-1 overflow-y-auto ${needsSetup ? "opacity-50" : ""}`} inert={locked}>
            <ConversationList />
          </div>

          {/* Models button at the bottom */}
          <div className="space-y-2 border-t border-border/50 p-3">
            <LlmSwitcher onStatusChange={setLlmStatus} />
            {canToggleThinking && (
              <label className="mb-3 flex cursor-pointer items-center justify-between gap-2 px-1 text-sm text-foreground">
                Thinking mode
                <input
                  type="checkbox"
                  role="switch"
                  checked={thinkingEnabled}
                  onChange={(event) => {
                    const enabled = event.target.checked;
                    setThinkingEnabled(enabled);
                    window.localStorage.setItem(THINKING_STORAGE_KEY, String(enabled));
                  }}
                  className="h-4 w-4 accent-blue-600"
                />
              </label>
            )}
            <button
              onClick={() => setModelPanelOpen(true)}
              disabled={needsSetup}
              className="w-full rounded-lg bg-muted py-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-border disabled:opacity-50 disabled:hover:bg-muted"
            >
              ⚙ Models
            </button>
            <button
              onClick={() => setLlmDialogOpen(true)}
              className={
                needsSetup
                  ? "w-full rounded-lg bg-blue-600 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700"
                  : "w-full rounded-lg bg-muted py-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-border"
              }
            >
              {needsSetup ? "⚙ Set up LLM" : "⚙ LLM connection"}
            </button>
            {SCENARIO_GEN_ENABLED && (
              <button
                onClick={() => setScenarioGenOpen((open) => !open)}
                className="w-full rounded-lg bg-muted py-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-border"
              >
                ⚙ Scenario generator
              </button>
            )}
          </div>
        </aside>

        {/* ── Main Chat Area ── */}
        <main
          className="relative flex min-w-0 flex-1 flex-col"
          onClick={needsSetup ? () => setLlmDialogOpen(true) : undefined}
        >
          {needsSetup && (
            <div
              role="status"
              className="flex items-center justify-center gap-3 border-b border-border bg-card px-4 py-2 text-sm text-muted-foreground"
            >
              Connect a language model to start chatting.
              <button type="button" className="font-medium text-blue-600 hover:underline dark:text-blue-400">
                Set up
              </button>
            </div>
          )}
          <div className="relative min-h-0 flex-1" inert={locked}>
            {llmBusy && (
              <div
                role="status"
                className="absolute inset-0 z-20 flex items-center justify-center bg-white/80 text-sm text-foreground backdrop-blur-xs dark:bg-gray-950/80"
              >
                Switching language model… chat is unavailable until it has loaded.
              </div>
            )}
            <Thread suggestions={WELCOME_SUGGESTIONS} Composer={ThreadComposer} />
            {SCENARIO_GEN_ENABLED && scenarioGenOpen && (
              <Suspense fallback={null}>
                <ScenarioGenPanel onClose={() => setScenarioGenOpen(false)} />
              </Suspense>
            )}
          </div>
        </main>
      </div>

      {/* ── LLM Connection Dialog ── */}
      {llmDialogOpen && <LlmSettingsDialog onClose={() => setLlmDialogOpen(false)} />}

      {/* ── Models Modal ── */}
      {modelPanelOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40"
          onClick={(e) => { if (e.target === e.currentTarget) setModelPanelOpen(false); }}
        >
          <div className="flex max-h-[85vh] w-full max-w-md flex-col rounded-xl bg-card shadow-xl">
            {/* Modal header */}
            <div className="flex items-center justify-between border-b border-border/50 px-5 py-4">
              <h2 className="text-sm font-bold text-foreground">Models</h2>
              <button
                onClick={() => setModelPanelOpen(false)}
                className="text-lg leading-none text-muted-foreground/70 hover:text-gray-600 dark:hover:text-gray-200"
                aria-label="Close"
              >
                ×
              </button>
            </div>

            {/* Modal body */}
            <div className="overflow-y-auto p-5 space-y-5">
              <section className="space-y-3">
                <div className="space-y-1">
                  <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    {isImageModel ? "Upload image model (.pt)" : "Upload model (.pkl)"}
                  </p>
                  <p className="text-[11px] leading-4 text-muted-foreground/70">
                    {isImageModel
                      ? "Image models use a smaller metadata card and skip training CSV fields."
                      : "Tabular and text models can import features from CSV and edit metadata below."}
                  </p>
                </div>
                <ModelUpload selectedFile={selectedFile} onFileSelect={setSelectedFile} />
                {!isImageModel && <CsvUpload csvFile={csvFile} onCsvFileSelect={setCsvFile} />}
                <MetadataForm
                  file={selectedFile}
                  csvFile={csvFile}
                  imageMode={imageModelMode}
                  onImageModeChange={setImageModelMode}
                  onCsvFileClear={handleCsvFileClear}
                  onUploadSuccess={handleUploadSuccess}
                />
              </section>

              <section className="space-y-2">
                <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                  Uploaded models
                </p>
                <ModelList refreshTrigger={modelRefresh} />
              </section>

              {ragModule && (
                <section className="space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                    Documents
                  </p>
                  <ragModule.RagLibraryPanel />
                </section>
              )}
            </div>
          </div>
        </div>
      )}
    </AssistantRuntimeProvider>
  );
}
