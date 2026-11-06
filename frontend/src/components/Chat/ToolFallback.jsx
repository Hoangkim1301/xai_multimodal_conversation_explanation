/**
 * Default card for a tool call with no registered tool UI (registered via
 * `assistantMessage.components.ToolFallback`). It shows the tool name and status
 * only. Arguments and results are shown in the tool trace below it (AssistantReasoningMessage.jsx).
 */

const STATUS_LABELS = {
  running: "Running…",
  complete: "Done",
  incomplete: "Failed",
  "requires-action": "Waiting for input",
};

function humanizeToolName(toolName) {
  if (typeof toolName !== "string" || !toolName) return "Tool";
  return toolName.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

export default function ToolFallback({ toolName, status }) {
  const label = STATUS_LABELS[status?.type] ?? "Done";

  return (
    <div
      role="status"
      className="flex items-center justify-between gap-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-900"
    >
      <span className="truncate font-medium text-slate-700 dark:text-slate-200">
        {humanizeToolName(toolName)}
      </span>
      <span className="shrink-0 text-xs text-slate-500 dark:text-slate-400">{label}</span>
    </div>
  );
}
