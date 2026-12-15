import { useEffect, useState, useSyncExternalStore } from "react";
import {
  ActionBarPrimitive,
  BranchPickerPrimitive,
  MessagePrimitive,
  useAuiState,
} from "@assistant-ui/react";
import { getRunDuration, subscribeToRunDuration } from "../../lib/runDuration";
import { fetchLlmName } from "../../services/api";
import { formatDuration } from "../../utils/formatDuration";
import MarkdownText from "./MarkdownText";

function parseToolResult(result) {
  if (typeof result === "object" && result !== null) return result;
  if (typeof result !== "string") return null;
  try {
    return JSON.parse(result);
  } catch {
    return null;
  }
}

function isRefused(result) {
  const data = parseToolResult(result);
  return Boolean(data && (data.error || data.status === "not_executed"));
}

function Json({ value }) {
  const text = typeof value === "string" ? value : JSON.stringify(value, null, 2);
  return <pre className="max-h-64 overflow-auto whitespace-pre-wrap">{text}</pre>;
}

/** One tool call: the model used, its registered result card, and a collapsed JSON trace. */
function ToolCall({ part }) {
  const parsed = parseToolResult(part.result);
  const modelUsed = parsed?.model_used;
  const card = part.toolUI && !isRefused(part.result) ? part.toolUI : null;

  return (
    <div className="my-2 space-y-2">
      {card && modelUsed ? (
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Model used: <strong>{modelUsed.name}</strong>
          {[modelUsed.modality, modelUsed.model_type].filter(Boolean).map((t) => ` · ${t}`)}
        </p>
      ) : null}
      {card}
      <details className="rounded-lg border border-slate-200 text-xs dark:border-slate-700">
        <summary className="cursor-pointer px-3 py-2 text-slate-500 dark:text-slate-400">
          Tool trace · <span className="font-mono">{part.toolName ?? "tool"}</span>
          {part.result === undefined ? " · running…" : ""}
        </summary>
        <div className="space-y-2 px-3 pb-3">
          <p className="font-semibold text-slate-500 dark:text-slate-400">Arguments</p>
          <Json value={part.args ?? {}} />
          {part.result !== undefined && (
            <>
              <p className="font-semibold text-slate-500 dark:text-slate-400">Result</p>
              <Json value={parsed ?? part.result} />
            </>
          )}
        </div>
      </details>
    </div>
  );
}

function Reasoning({ text }) {
  return (
    <details className="my-2 rounded-lg border border-slate-200 text-xs dark:border-slate-700">
      <summary className="cursor-pointer px-3 py-2 text-slate-500 dark:text-slate-400">
        Reasoning
      </summary>
      <p className="whitespace-pre-wrap px-3 pb-3 text-slate-500 dark:text-slate-400">{text}</p>
    </details>
  );
}

export function BranchPicker() {
  return (
    <BranchPickerPrimitive.Root
      hideWhenSingleBranch
      className="flex items-center gap-1 text-xs text-slate-500"
    >
      <BranchPickerPrimitive.Previous aria-label="Previous branch">‹</BranchPickerPrimitive.Previous>
      <BranchPickerPrimitive.Number />/<BranchPickerPrimitive.Count />
      <BranchPickerPrimitive.Next aria-label="Next branch">›</BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
}

/** Copy, reload, model name and run time. Shown on the last message only, once it is done. */
function Actions() {
  const [llmName, setLlmName] = useState(null);
  useEffect(() => {
    fetchLlmName().then(setLlmName);
  }, []);
  const messageId = useAuiState((s) => s.message.id);
  const durationMs = useSyncExternalStore(subscribeToRunDuration, () => getRunDuration(messageId));
  const duration = formatDuration(durationMs);

  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
      autohide="not-last"
      className="mt-1 flex items-center gap-3 text-xs text-slate-400 dark:text-slate-500"
    >
      <ActionBarPrimitive.Copy>Copy</ActionBarPrimitive.Copy>
      <ActionBarPrimitive.Reload>Retry</ActionBarPrimitive.Reload>
      {llmName ? <span>LLM: {llmName}</span> : null}
      {duration ? <span>Took {duration}</span> : null}
    </ActionBarPrimitive.Root>
  );
}

export default function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="py-2">
      <MessagePrimitive.Parts>
        {({ part }) => {
          if (part.type === "text") return <MarkdownText />;
          if (part.type === "reasoning") return <Reasoning text={part.text} />;
          if (part.type === "tool-call") return <ToolCall part={part} />;
          return null;
        }}
      </MessagePrimitive.Parts>
      <BranchPicker />
      <Actions />
    </MessagePrimitive.Root>
  );
}
