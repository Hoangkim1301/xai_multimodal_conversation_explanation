import { AssistantRuntimeProvider } from "@assistant-ui/react";
import { Thread } from "@assistant-ui/react-ui";
import AssistantReasoningMessage from "./components/Chat/AssistantReasoningMessage";
import { useXAIRuntime } from "./hooks/useLangGraphRuntime";

export default function App() {
  const runtime = useXAIRuntime();

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <div className="h-screen">
        <Thread components={{ AssistantMessage: AssistantReasoningMessage }} />
      </div>
    </AssistantRuntimeProvider>
  );
}
