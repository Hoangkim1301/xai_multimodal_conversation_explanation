import { lazy, Suspense, useEffect, useMemo, useState } from "react";
import { AssistantRuntimeProvider, AuiConfig, Tools } from "@assistant-ui/react";
import { Blocks, Boxes, Factory, FileText, Plug, SlidersHorizontal } from "lucide-react";
import Thread from "./components/Chat/Thread";
import ConversationList from "./components/Chat/ConversationList";
import ChatImageComposer from "./components/Instance/ChatImageComposer";
import ConnectionPanel from "./components/Settings/ConnectionPanel";
import FeaturesPanel from "./components/Settings/FeaturesPanel";
import GeneralPanel from "./components/Settings/GeneralPanel";
import LoadSamplesButton from "./components/Samples/LoadSamplesButton";
import ModelsPanel from "./components/Settings/ModelsPanel";
import SettingsDialog from "./components/Settings/SettingsDialog";
import { useSetup } from "./components/Setup/setupContext";
import { useClusterLlm } from "./hooks/useClusterLlm";
import { useModels } from "./hooks/useModels";
import { toolkit, withRagTool } from "./toolkit";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";
import { checkFactoryAvailable, checkRagAvailable, supportsThinkingToggle } from "./services/api";
import { onLlmSetupSaved, getPreferences, savePreferences } from "./services/setupApi";
import { welcomeSuggestions } from "./utils/welcome";

// Scenario generator test UI (plugin, off by default). With the flag unset the chunk is never
// requested: the lazy import is only reached when the button exists.
const SCENARIO_GEN_ENABLED = import.meta.env.VITE_SCENARIO_GEN_ENABLED === "true";
const ScenarioGenPanel = SCENARIO_GEN_ENABLED
  ? lazy(() => import("./plugins/scenario-gen/ScenarioGenPanel.jsx"))
  : null;

const THEME_STORAGE_KEY = "xai-theme";

function getInitialTheme() {
  const savedTheme = window.localStorage.getItem(THEME_STORAGE_KEY);
  return savedTheme === "dark" ? "dark" : "light";
}

export default function App() {
  // Runtime lives at the top level so AssistantRuntimeProvider wraps
  // both the sidebar (ConversationList) and the chat area. This lets
  // ConversationList use useThreadListNew / useThreadListItemTrigger.
  const [canToggleThinking, setCanToggleThinking] = useState(false);
  const [thinkingEnabled, setThinkingEnabled] = useState(true);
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

  // Factory dashboard: a separate chunk, loaded only when the backend mounts the factory routes.
  const [factoryModule, setFactoryModule] = useState(null);
  // A link ending in #factory opens this page directly, without the setup window in front of it.
  const [view, setView] = useState(window.location.hash === "#factory" ? "factory" : "chat");
  useEffect(() => {
    const controller = new AbortController();
    checkFactoryAvailable(controller.signal)
      .then((enabled) => (enabled ? import("./components/Factory/index.js") : null))
      .then((loaded) => {
        if (!controller.signal.aborted) setFactoryModule(loaded);
      })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  async function askAboutMachine(question) {
    setView("chat");
    await runtime.threads.switchToNewThread();
    runtime.thread.append(question);
  }

  const cluster = useClusterLlm();
  const llmBusy = cluster.loading;
  const activeLlm = cluster.status?.active ?? null;

  const [setupSaves, setSetupSaves] = useState(0);
  useEffect(() => onLlmSetupSaved(() => setSetupSaves((count) => count + 1)), []);

  // Checked again after a settings change: document search can be switched on and off.
  useEffect(() => {
    const controller = new AbortController();
    checkRagAvailable(controller.signal)
      .then((enabled) => (enabled ? import("./components/Rag/index.js") : null))
      .then((loaded) => {
        if (!controller.signal.aborted) setRagModule(loaded);
      })
      .catch(() => {});
    return () => controller.abort();
  }, [setupSaves]);

  useEffect(() => {
    getPreferences()
      .then((preferences) => setThinkingEnabled(preferences.thinking_enabled !== false))
      .catch(() => {});
  }, [setupSaves]);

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
  // Without a saved connection the app is visible but locked, and the setup window starts open.
  const { configured } = useSetup();
  const models = useModels();
  const needsSetup = !configured;
  const locked = needsSetup ? "" : undefined; // value for the `inert` attribute
  // The open tab of the settings window, or null while it is closed.
  const [settingsTab, setSettingsTab] = useState(needsSetup && view === "chat" ? "connection" : null);
  const [lastTab, setLastTab] = useState("connection");
  const [scenarioGenOpen, setScenarioGenOpen] = useState(false);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  }, [theme]);

  const activeToolkit = useMemo(() => (ragModule ? withRagTool(toolkit, ragModule.SearchDocumentsToolUI) : toolkit), [ragModule]);
  const config = AuiConfig({ tools: Tools({ toolkit: activeToolkit }) });

  function openSettings(tab) {
    setSettingsTab(tab);
    setLastTab(tab);
  }

  const closeSettings = () => setSettingsTab(null);

  function changeThinking(enabled) {
    setThinkingEnabled(enabled);
    savePreferences({ thinking_enabled: enabled }).catch(() => setThinkingEnabled(!enabled));
  }

  const settingsTabs = [
    {
      id: "connection",
      label: "Connections",
      icon: Plug,
      heading: needsSetup ? "Connect a language model" : "Connections",
      content: <ConnectionPanel cluster={cluster} onClose={closeSettings} />,
    },
    { id: "models", label: "Models", icon: Boxes, disabled: needsSetup, content: <ModelsPanel /> },
    {
      id: "features",
      label: "Features",
      icon: Blocks,
      disabled: needsSetup,
      content: <FeaturesPanel />,
    },
    ragModule && {
      id: "documents",
      label: "Documents",
      icon: FileText,
      disabled: needsSetup,
      content: <ragModule.RagLibraryPanel />,
    },
    {
      id: "general",
      label: "General",
      icon: SlidersHorizontal,
      content: (
        <GeneralPanel
          theme={theme}
          onThemeChange={setTheme}
          thinking={
            canToggleThinking ? { enabled: thinkingEnabled, onChange: changeThinking } : null
          }
          onOpenScenarioGen={
            SCENARIO_GEN_ENABLED && !needsSetup
              ? () => {
                  setScenarioGenOpen(true);
                  closeSettings();
                }
              : null
          }
        />
      ),
    },
  ].filter(Boolean);

  return (
    <AssistantRuntimeProvider runtime={runtime} config={config}>
      <div className="flex h-screen overflow-hidden bg-muted">
        {/* ── Left Sidebar: Conversations ── */}
        <aside className="w-60 shrink-0 flex flex-col border-r border-gray-200 bg-card dark:border-gray-800">
          {/* Header */}
          <div className="border-b border-border/50 p-4">
            <h1 className="text-sm font-bold text-foreground">XAI Agent</h1>
            <p className="text-xs text-muted-foreground/70">Conversational Explainability</p>
          </div>

          {/* Conversation list (includes "New Chat" button) */}
          {factoryModule && (
            <nav className="border-b border-border/50 p-3">
              <button
                type="button"
                aria-pressed={view === "factory"}
                onClick={() => setView(view === "factory" ? "chat" : "factory")}
                className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium text-muted-foreground hover:bg-muted aria-pressed:bg-blue-50 aria-pressed:text-blue-700 dark:aria-pressed:bg-blue-950/40 dark:aria-pressed:text-blue-300"
              >
                <Factory className="size-4" aria-hidden="true" />
                Factory dashboard
              </button>
            </nav>
          )}

          {/* Any click in the conversation list goes back to the chat. */}
          <div
            className={`flex-1 overflow-y-auto ${needsSetup ? "opacity-50" : ""}`}
            inert={locked}
            onClick={() => setView("chat")}
          >
            <ConversationList />
          </div>

          <div className="border-t border-border/50 p-3">
            <button
              type="button"
              onClick={() => openSettings(needsSetup ? "connection" : lastTab)}
              className={
                needsSetup
                  ? "w-full rounded-lg bg-blue-600 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700"
                  : "w-full rounded-lg bg-muted py-2 text-xs font-medium text-muted-foreground transition-colors hover:bg-border"
              }
            >
              ⚙ Settings
            </button>
          </div>
        </aside>

        {/* ── Main Chat Area ── */}
        <main
          className="relative flex min-w-0 flex-1 flex-col"
          onClick={needsSetup && view === "chat" ? () => openSettings("connection") : undefined}
        >
          {factoryModule && view === "factory" && (
            <factoryModule.FactoryDashboard
              models={models}
              canAsk={!needsSetup && !llmBusy}
              onAsk={askAboutMachine}
            />
          )}
          {needsSetup && view === "chat" && (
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
          <div className={view === "chat" || !factoryModule ? "relative min-h-0 flex-1" : "hidden"} inert={locked}>
            {llmBusy && (
              <div
                role="status"
                className="absolute inset-0 z-20 flex items-center justify-center bg-white/80 text-sm text-foreground backdrop-blur-xs dark:bg-gray-950/80"
              >
                Switching language model… chat is unavailable until it has loaded.
              </div>
            )}
            <Thread
              suggestions={welcomeSuggestions(models ?? [])}
              Composer={ThreadComposer}
              emptyExtra={models?.length === 0 ? <LoadSamplesButton className="mt-3" /> : null}
            />
            {SCENARIO_GEN_ENABLED && scenarioGenOpen && (
              <Suspense fallback={null}>
                <ScenarioGenPanel onClose={() => setScenarioGenOpen(false)} />
              </Suspense>
            )}
          </div>
        </main>
      </div>

      {settingsTab && (
        <SettingsDialog
          tabs={settingsTabs}
          tab={settingsTab}
          onTabChange={openSettings}
          onClose={closeSettings}
        />
      )}
    </AssistantRuntimeProvider>
  );
}
