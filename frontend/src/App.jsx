import { useState } from "react";
import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { Thread } from "@assistant-ui/react-ui";
import AssistantReasoningMessage from "./components/Chat/AssistantReasoningMessage";
import MarkdownText from "./components/Chat/MarkdownText";
import ConversationList from "./components/Chat/ConversationList";
import ModelUpload from "./components/Upload/ModelUpload";
import CsvUpload from "./components/Upload/CsvUpload";
import MetadataForm from "./components/Upload/MetadataForm";
import ModelList from "./components/Upload/ModelList";
import StepIndicator from "./components/Chat/StepIndicator";
import PredictionCardToolUI from "./components/Explanation/PredictionCard";
import LlmOpinionCardToolUI from "./components/Explanation/LlmOpinionCard";
import LocalExplanationToolUI from "./components/Explanation/LocalExplanation";
import InstanceUpload from "./components/Instance/InstanceUpload";
import GlobalExplanationToolUI from "./components/Explanation/GlobalExplanation";
import CounterfactualTableToolUI from "./components/Explanation/CounterfactualTable";
import WhyNotExplanationToolUI from "./components/Explanation/WhyNotExplanation";
import HowToStillCardToolUI from "./components/Explanation/HowToStillCard";
import WhatIfCardToolUI from "./components/Explanation/WhatIfCard";
import PerformanceMetricsToolUI from "./components/Explanation/PerformanceMetrics";
import ModelInfoCardToolUI from "./components/Explanation/ModelInfoCard";
import DataInfoCardToolUI from "./components/Explanation/DataInfoCard";
import OutputInfoCardToolUI from "./components/Explanation/OutputInfoCard";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";

export default function App() {
  // Runtime lives at the top level so AssistantRuntimeProvider wraps
  // both the sidebar (ConversationList) and the chat area. This lets
  // ConversationList use useThreadListNew / useThreadListItemTrigger.
  const runtime = useXAIRuntime();

  const [modelPanelOpen, setModelPanelOpen] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [csvFile, setCsvFile] = useState(null);
  const [modelRefresh, setModelRefresh] = useState(0);
  const isImageModel = selectedFile?.name?.toLowerCase().endsWith(".pt");

  function handleUploadSuccess() {
    setSelectedFile(null);
    setCsvFile(null);
    setModelRefresh((n) => n + 1);
  }

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <PredictionCardToolUI />
      <LlmOpinionCardToolUI />
      <LocalExplanationToolUI />
      <GlobalExplanationToolUI />
      <CounterfactualTableToolUI />
      <WhyNotExplanationToolUI />
      <HowToStillCardToolUI />
      <WhatIfCardToolUI />
      <PerformanceMetricsToolUI />
      <ModelInfoCardToolUI />
      <DataInfoCardToolUI />
      <OutputInfoCardToolUI />
      <div className="flex h-screen overflow-hidden bg-gray-50">
        {/* ── Left Sidebar: Conversations ── */}
        <aside className="w-60 shrink-0 flex flex-col border-r border-gray-200 bg-white">
          {/* Header */}
          <div className="p-4 border-b border-gray-100">
            <h1 className="text-sm font-bold text-gray-800">XAI Agent</h1>
            <p className="text-xs text-gray-400">Conversational Explainability</p>
          </div>

          {/* Conversation list (includes "New Chat" button) */}
          <div className="flex-1 overflow-y-auto">
            <ConversationList />
          </div>

          {/* Instance upload button */}
          <div className="p-3 border-t border-gray-100">
            <InstanceUpload onUploadSuccess={(result) => console.log("Uploaded:", result.instance_id)} />
          </div>

          {/* Models button at the bottom */}
          <div className="p-3 border-t border-gray-100">
            <button
              onClick={() => setModelPanelOpen(true)}
              className="w-full rounded-lg bg-gray-100 py-2 text-xs font-medium text-gray-600 hover:bg-gray-200 transition-colors"
            >
              ⚙ Models
            </button>
          </div>
        </aside>

        {/* ── Main Chat Area ── */}
        <main className="flex-1 min-w-0">
          <Thread
            components={{ AssistantMessage: AssistantReasoningMessage }}
            assistantMessage={{ components: { Text: MarkdownText } }}
          />
          <StepIndicator />
        </main>
      </div>

      {/* ── Models Modal ── */}
      {modelPanelOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/40"
          onClick={(e) => { if (e.target === e.currentTarget) setModelPanelOpen(false); }}
        >
          <div className="bg-white rounded-xl shadow-xl w-full max-w-md max-h-[85vh] flex flex-col">
            {/* Modal header */}
            <div className="flex items-center justify-between px-5 py-4 border-b border-gray-100">
              <h2 className="text-sm font-bold text-gray-800">Models</h2>
              <button
                onClick={() => setModelPanelOpen(false)}
                className="text-gray-400 hover:text-gray-600 text-lg leading-none"
                aria-label="Close"
              >
                ×
              </button>
            </div>

            {/* Modal body */}
            <div className="overflow-y-auto p-5 space-y-5">
              <section className="space-y-3">
                <div className="space-y-1">
                  <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                    {isImageModel ? "Upload image model (.pt)" : "Upload model (.pkl)"}
                  </p>
                  <p className="text-[11px] leading-4 text-gray-400">
                    {isImageModel
                      ? "Image models use a smaller metadata card and skip training CSV fields."
                      : "Tabular and text models can import features from CSV and edit metadata below."}
                  </p>
                </div>
                <ModelUpload selectedFile={selectedFile} onFileSelect={setSelectedFile} />
                {!isImageModel && <CsvUpload csvFile={csvFile} onCsvFileSelect={setCsvFile} />}
                <MetadataForm file={selectedFile} csvFile={csvFile} onCsvFileClear={() => setCsvFile(null)} onUploadSuccess={handleUploadSuccess} />
              </section>

              <section className="space-y-2">
                <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                  Uploaded models
                </p>
                <ModelList refreshTrigger={modelRefresh} />
              </section>
            </div>
          </div>
        </div>
      )}
    </AssistantRuntimeProvider>
  );
}
