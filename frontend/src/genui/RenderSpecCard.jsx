import { useMemo } from "react";
import { useAui } from "@assistant-ui/react";
import { SpecRenderer } from "generative-frame/spec/react";
import { buildGenuiCatalog } from "./catalog";
import { isSpecError, specForPart } from "./specState";
import ToolResultElement from "./ToolResultElement";
import "./genui.css";

// Built once: the catalog validates props, `components` draws them (docs/adr/0009).
const { catalog, components } = buildGenuiCatalog(({ call_id: callId }) => (
  <ToolResultElement callId={callId} />
));

function Skeleton() {
  return (
    <div className="animate-pulse space-y-2 rounded-lg border border-border p-4">
      <div className="h-3 w-1/3 rounded-sm bg-border" />
      <div className="h-16 rounded-sm bg-border" />
    </div>
  );
}

// Handlers for the built-in actions. They run only from a component event, never a `watch`.
function useSpecHandlers() {
  const aui = useAui();
  return useMemo(
    () => ({
      sendMessage: (params, source) => {
        if (source?.kind !== "event") return;
        const text = String(params.text ?? "").trim();
        if (text) aui.thread.append({ role: "user", content: [{ type: "text", text }] });
      },
      copyText: (params, source) => {
        if (source?.kind !== "event") return;
        void navigator.clipboard?.writeText(String(params.text ?? ""));
      },
    }),
    [aui],
  );
}

function RenderSpecView({ args, result, artifact, status }) {
  const handlers = useSpecHandlers();
  const running = status?.type === "running" || result === undefined;
  const shown = specForPart({ args, artifact, running });
  if (isSpecError(result) && !shown) {
    return <p className="text-sm text-red-600 dark:text-red-400">{result}</p>;
  }
  if (!shown) return <Skeleton />;
  return (
    <div className="genui-root" data-genui="spec">
      <SpecRenderer
        spec={shown.spec}
        catalog={catalog}
        components={components}
        handlers={handlers}
        streaming={shown.streaming}
      />
    </div>
  );
}

// Toolkit entry for `render_spec` (see src/toolkit.js, which loads this chunk lazily).
const RenderSpecToolUI = { type: "backend", render: RenderSpecView };

export default RenderSpecToolUI;
