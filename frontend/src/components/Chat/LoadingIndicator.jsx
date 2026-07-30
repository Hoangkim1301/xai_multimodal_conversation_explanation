import { useAuiState } from "@assistant-ui/react";

export default function LoadingIndicator() {
  const isRunning = useAuiState((s) => s.threads.main?.isRunning ?? false);

  if (!isRunning) return null;

  return (
    <div
      className="pointer-events-none fixed bottom-16 left-1/2 flex -translate-x-1/2 items-center justify-center gap-1.5 rounded-full bg-white/80 px-4 py-2 shadow-sm dark:bg-gray-900/80"
      role="status"
      aria-label="Agent is thinking"
    >
      <span className="flex gap-1">
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400 dark:bg-gray-500 [animation-delay:0ms]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400 dark:bg-gray-500 [animation-delay:150ms]" />
        <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-gray-400 dark:bg-gray-500 [animation-delay:300ms]" />
      </span>
    </div>
  );
}
