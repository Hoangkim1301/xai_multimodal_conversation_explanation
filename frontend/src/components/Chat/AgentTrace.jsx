import { useState } from "react";
import { useMessage } from "@assistant-ui/react";

function AgentTrace() {
  const message = useMessage((state) => state);

  const reasoningParts = message.content.filter((p) => p.type === "reasoning");
  const toolCallParts = message.content.filter((p) => p.type === "tool-call");
  const hasTrace = reasoningParts.length > 0 || toolCallParts.length > 0;
  const [isOpen, setIsOpen] = useState(false);

  if (!hasTrace) return null;

  return (
    <div className="mb-3 rounded-xl border border-slate-200 bg-slate-50">
      <button
        type="button"
        className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium text-slate-700"
        onClick={() => setIsOpen((open) => !open)}
      >
        <span>Agent Trace</span>
        <span className="text-xs uppercase tracking-[0.2em] text-slate-500">
          {isOpen ? "Hide" : "Show"}
        </span>
      </button>
      {isOpen ? (
        <div className="border-t border-slate-200 px-4 py-3 space-y-3">
          {reasoningParts.map((part, i) => (
            <div key={`reasoning-${i}`}>
              <div className="text-xs font-semibold text-slate-500 mb-1">Reasoning</div>
              <div className="text-sm leading-6 text-slate-600 whitespace-pre-wrap">
                {part.text}
              </div>
            </div>
          ))}
          {toolCallParts.map((part, i) => (
            <div key={`toolcall-${i}`}>
              <div className="text-xs font-semibold text-slate-500 mb-1">
                Tool Call: {part.toolName}
              </div>
              <pre className="text-xs bg-slate-100 rounded p-2 overflow-x-auto text-slate-700 ">
                {JSON.stringify(part.args, null, 2)}
              </pre>
              {part.result !== undefined ? (
                 <div className="mt-2">
                   <div className="text-xs font-semibold text-slate-500 mb-1">
                     Result: {part.toolName}
                    </div>
                    <pre className="text-xs bg-slate-100 rounded p-2 overflow-auto max-h-64 text-slate-700 whitespace-pre-wrap break-all">
                      {(() => {
                        const raw = typeof part.result === "string"
                          ? (() => { try { return JSON.parse(part.result) } catch { return part.result } })()
                          : part.result;
                        return typeof raw === "string" ? raw : JSON.stringify(raw, null, 2);
                      })()}
                    </pre>
                 </div>
               ) : null}
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

export default AgentTrace;
