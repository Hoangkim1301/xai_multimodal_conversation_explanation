import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from "react";
import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { Thread } from "@assistant-ui/react-ui";
import AssistantReasoningMessage from "./components/Chat/AssistantReasoningMessage";
import ChatUserMessage from "./components/Chat/ChatUserMessage";
import MarkdownText from "./components/Chat/MarkdownText";
import ToolFallback from "./components/Chat/ToolFallback";
import ConversationList from "./components/Chat/ConversationList";
import LlmSwitcher from "./components/Chat/LlmSwitcher";
import ModelUpload from "./components/Upload/ModelUpload";
import CsvUpload from "./components/Upload/CsvUpload";
import MetadataForm from "./components/Upload/MetadataForm";
import ModelList from "./components/Upload/ModelList";
import PredictionCardToolUI from "./components/Explanation/PredictionCard";
import LlmOpinionCardToolUI from "./components/Explanation/LlmOpinionCard";
import LocalExplanationToolUI from "./components/Explanation/LocalExplanation";
import ChatImageComposer from "./components/Instance/ChatImageComposer";
import { PendingRunIndicator } from "./components/Chat/RunningIndicator";
import GlobalExplanationToolUI from "./components/Explanation/GlobalExplanation";
import CounterfactualTableToolUI from "./components/Explanation/CounterfactualTable";
import WhyNotExplanationToolUI from "./components/Explanation/WhyNotExplanation";
import HowToStillCardToolUI from "./components/Explanation/HowToStillCard";
import PerformanceMetricsToolUI from "./components/Explanation/PerformanceMetrics";
import ModelInfoCardToolUI from "./components/Explanation/ModelInfoCard";
import DataInfoCardToolUI from "./components/Explanation/DataInfoCard";
import OutputInfoCardToolUI from "./components/Explanation/OutputInfoCard";
import LlmSettingsDialog from "./components/Setup/LlmSettingsDialog";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";
import { checkRagAvailable, supportsThinkingToggle } from "./services/api";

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
        <ChatImageComposer
          {...props}
          documentAccept={ragModule.DOCUMENT_ACCEPT}
          DocumentChip={ragModule.DocumentDraftChip}
        />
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
  }, [activeLlm, llmBusy]);

  const [theme, setTheme] = useState(getInitialTheme);
  const [modelPanelOpen, setModelPanelOpen] = useState(false);
  const [llmDialogOpen, setLlmDialogOpen] = useState(false);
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

  const handleCsvFileClear = useCallback(() => setCsvFile(null), []);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <PredictionCardToolUI />
      <LlmOpinionCardToolUI />
      <LocalExplanationToolUI />
      <GlobalExplanationToolUI />
      <CounterfactualTableToolUI />
      <WhyNotExplanationToolUI />
      <HowToStillCardToolUI />
      <PerformanceMetricsToolUI />
      <ModelInfoCardToolUI />
      <DataInfoCardToolUI />
      <OutputInfoCardToolUI />
      {ragModule && <ragModule.SearchDocumentsToolUI />}
      <div className="flex h-screen overflow-hidden bg-gray-50 dark:bg-gray-950">
        {/* ── Left Sidebar: Conversations ── */}
        <aside className="w-60 shrink-0 flex flex-col border-r border-gray-200 bg-white dark:border-gray-800 dark:bg-gray-900">
          {/* Header */}
          <div className="flex items-start justify-between gap-3 border-b border-gray-100 p-4 dark:border-gray-800">
            <div>
              <h1 className="text-sm font-bold text-gray-800 dark:text-gray-100">XAI Agent</h1>
              <p className="text-xs text-gray-400 dark:text-gray-500">Conversational Explainability</p>
            </div>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
              aria-pressed={theme === "dark"}
              className="rounded-md p-1.5 text-gray-500 transition-colors hover:bg-gray-100 hover:text-gray-700 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-500 dark:text-gray-400 dark:hover:bg-gray-800 dark:hover:text-gray-200"
            >
              <span aria-hidden="true">{theme === "dark" ? "☀" : "☾"}</span>
            </button>
          </div>

          {/* Conversation list (includes "New Chat" button) */}
          <div className="flex-1 overflow-y-auto">
            <ConversationList />
          </div>

          {/* Models button at the bottom */}
          <div className="space-y-2 border-t border-gray-100 p-3 dark:border-gray-800">
            <LlmSwitcher onStatusChange={setLlmStatus} />
            {canToggleThinking && (
              <label className="mb-3 flex cursor-pointer items-center justify-between gap-2 px-1 text-sm text-gray-700 dark:text-gray-200">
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
              className="w-full rounded-lg bg-gray-100 py-2 text-xs font-medium text-gray-600 transition-colors hover:bg-gray-200 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700"
            >
              ⚙ Models
            </button>
            <button
              onClick={() => setLlmDialogOpen(true)}
              className="w-full rounded-lg bg-gray-100 py-2 text-xs font-medium text-gray-600 transition-colors hover:bg-gray-200 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700"
            >
              ⚙ LLM connection
            </button>
            {SCENARIO_GEN_ENABLED && (
              <button
                onClick={() => setScenarioGenOpen((open) => !open)}
                className="w-full rounded-lg bg-gray-100 py-2 text-xs font-medium text-gray-600 transition-colors hover:bg-gray-200 dark:bg-gray-800 dark:text-gray-300 dark:hover:bg-gray-700"
              >
                ⚙ Scenario generator
              </button>
            )}
          </div>
        </aside>

        {/* ── Main Chat Area ── */}
        <main className="relative flex-1 min-w-0">
          {llmBusy && (
            <div
              role="status"
              className="absolute inset-0 z-20 flex items-center justify-center bg-white/80 text-sm text-gray-700 backdrop-blur-sm dark:bg-gray-950/80 dark:text-gray-200"
            >
              Switching language model… chat is unavailable until it has loaded.
            </div>
          )}
          <Thread
            components={{
              AssistantMessage: AssistantReasoningMessage,
              UserMessage: ChatUserMessage,
              Composer: ThreadComposer,
              MessagesFooter: PendingRunIndicator,
            }}
            assistantMessage={{ components: { Text: MarkdownText, ToolFallback } }}
            welcome={{ suggestions: WELCOME_SUGGESTIONS }}
          />
          {SCENARIO_GEN_ENABLED && scenarioGenOpen && (
            <Suspense fallback={null}>
              <ScenarioGenPanel onClose={() => setScenarioGenOpen(false)} />
            </Suspense>
          )}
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
          <div className="flex max-h-[85vh] w-full max-w-md flex-col rounded-xl bg-white shadow-xl dark:bg-gray-900">
            {/* Modal header */}
            <div className="flex items-center justify-between border-b border-gray-100 px-5 py-4 dark:border-gray-800">
              <h2 className="text-sm font-bold text-gray-800 dark:text-gray-100">Models</h2>
              <button
                onClick={() => setModelPanelOpen(false)}
                className="text-lg leading-none text-gray-400 hover:text-gray-600 dark:text-gray-500 dark:hover:text-gray-200"
                aria-label="Close"
              >
                ×
              </button>
            </div>

            {/* Modal body */}
            <div className="overflow-y-auto p-5 space-y-5">
              <section className="space-y-3">
                <div className="space-y-1">
                  <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                    {isImageModel ? "Upload image model (.pt)" : "Upload model (.pkl)"}
                  </p>
                  <p className="text-[11px] leading-4 text-gray-400 dark:text-gray-500">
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
                <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
                  Uploaded models
                </p>
                <ModelList refreshTrigger={modelRefresh} />
              </section>

              {ragModule && (
                <section className="space-y-2">
                  <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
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
