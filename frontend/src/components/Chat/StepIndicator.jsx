import { useSyncExternalStore } from "react";
import { useAuiState } from "@assistant-ui/react";
import { getAgentStep, subscribeToAgentStep } from "../../lib/agentStep";

export default function StepIndicator({ inline = false }) {
  const isRunning = useAuiState((s) => s.threads.main?.isRunning ?? false);
  const step = useSyncExternalStore(subscribeToAgentStep, getAgentStep);

  if (!isRunning) return null;

  const label = step?.label ?? null;
  const stepKey = step?.step ?? null;

  const dotColor =
    stepKey === "tool_selected" || stepKey === "running_tool" || stepKey === "routing_model"
      ? "bg-blue-400"
      : "bg-gray-400";

  return (
    <div
      className={inline
        ? "flex items-center gap-2 whitespace-nowrap rounded-full bg-white/80 px-2 py-1 shadow-sm dark:bg-gray-900/80"
        : "pointer-events-none fixed bottom-16 left-1/2 flex -translate-x-1/2 items-center justify-center gap-2 rounded-full bg-white/80 px-4 py-2 shadow-sm dark:bg-gray-900/80"}
      role="status"
      aria-label={label ?? "Agent is thinking"}
    >
      <span className="flex gap-1">
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:0ms]`}
        />
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:150ms]`}
        />
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:300ms]`}
        />
      </span>

      {label && (
        <span className="text-xs font-medium text-gray-600 whitespace-nowrap">
          {label}
        </span>
      )}
    </div>
  );
}
