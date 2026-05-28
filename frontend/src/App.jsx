import { useState } from "react";
import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { Thread } from "@assistant-ui/react-ui";
import AssistantReasoningMessage from "./components/Chat/AssistantReasoningMessage";
import ModelUpload from "./components/Upload/ModelUpload";
import MetadataForm from "./components/Upload/MetadataForm";
import ModelList from "./components/Upload/ModelList";
import PredictionCardToolUI from "./components/Explanation/PredictionCard";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";

export default function App() {
  const runtime = useXAIRuntime();
  const [selectedFile, setSelectedFile] = useState(null);
  const [refreshTrigger, setRefreshTrigger] = useState(0);

  function handleUploadSuccess() {
    setSelectedFile(null);
    setRefreshTrigger((n) => n + 1);
  }

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      {/* Register XAI tool UI components */}
      <PredictionCardToolUI />

      <div className="flex h-screen overflow-hidden bg-gray-50">
        {/* ── Sidebar ── */}
        <aside className="w-72 shrink-0 flex flex-col border-r border-gray-200 bg-white overflow-y-auto">
          <div className="p-4 border-b border-gray-100">
            <h1 className="text-sm font-bold text-gray-800">XAI Agent</h1>
            <p className="text-xs text-gray-400">Conversational Explainability</p>
          </div>

          <div className="p-4 space-y-5 flex-1">
            {/* Upload section */}
            <section className="space-y-3">
              <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                Upload model
              </p>
              <ModelUpload
                selectedFile={selectedFile}
                onFileSelect={setSelectedFile}
              />
              <MetadataForm
                file={selectedFile}
                onUploadSuccess={handleUploadSuccess}
              />
            </section>

            {/* Model list section */}
            <section className="space-y-2">
              <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                Uploaded models
              </p>
              <ModelList refreshTrigger={refreshTrigger} />
            </section>
          </div>
        </aside>

        {/* ── Chat ── */}
        <main className="flex-1 min-w-0">
          <Thread components={{ AssistantMessage: AssistantReasoningMessage }} />
        </main>
      </div>
    </AssistantRuntimeProvider>
  );
}
