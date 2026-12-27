import SandboxFrame from "./SandboxFrame";
import { isWidgetError, widgetForPart } from "./widgetState";

function Skeleton() {
  return (
    <div
      className="animate-pulse space-y-2 rounded-lg border border-border p-4"
      role="status"
      aria-label="Building widget"
    >
      <div className="h-3 w-1/3 rounded-sm bg-border" />
      <div className="h-24 rounded-sm bg-border" />
    </div>
  );
}

// Draws the artifact of `build_widget` / `edit_widget` in the sandbox frame (docs/adr/0010).
// The code is written by a separate model call, so there is nothing to stream: skeleton, then frame.
function WidgetView({ result, artifact, status }) {
  const running = status?.type === "running" || result === undefined;
  const widget = widgetForPart({ artifact });
  if (isWidgetError(result) && !widget) {
    return <p className="text-sm text-red-600 dark:text-red-400">{result}</p>;
  }
  if (!widget) return running ? <Skeleton /> : null;
  return (
    <div className="space-y-2 rounded-lg border border-border p-3" data-genui="widget">
      <div className="flex items-baseline justify-between gap-2 text-sm">
        <span className="font-medium">{widget.title}</span>
        <span className="text-xs text-muted-foreground">v{widget.version}</span>
      </div>
      <SandboxFrame code={widget.html} />
    </div>
  );
}

// Toolkit entry for `build_widget` and `edit_widget` (see src/toolkit.js, which loads this lazily).
const WidgetToolUI = { type: "backend", render: WidgetView };

export default WidgetToolUI;
