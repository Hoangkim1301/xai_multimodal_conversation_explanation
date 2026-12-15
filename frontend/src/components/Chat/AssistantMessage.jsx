import { CheckIcon, CopyIcon, RefreshCwIcon } from "lucide-react";
import { useEffect, useState, useSyncExternalStore } from "react";
import {
  ActionBarPrimitive,
  AuiIf,
  BranchPickerPrimitive,
  MessagePrimitive,
  groupPartByType,
  useAuiState,
} from "@assistant-ui/react";
import {
  ReasoningContent,
  ReasoningRoot,
  ReasoningText,
  ReasoningTrigger,
} from "../assistant-ui/elements/reasoning";
import { ghostButton } from "../assistant-ui/elements/surfaces";
import { cn } from "@/lib/utils";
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

/** Consecutive reasoning parts fold into one disclosure that stays open while it streams. */
const groupBy = groupPartByType({ reasoning: ["group-reasoning"] });

function ReasoningGroup({ running, children }) {
  return (
    <ReasoningRoot streaming={running}>
      <ReasoningTrigger active={running} />
      <ReasoningContent aria-busy={running}>
        <ReasoningText>{children}</ReasoningText>
      </ReasoningContent>
    </ReasoningRoot>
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

const actionButton = cn(ghostButton, "size-7");

/** Copy, regenerate, model name and run time. Shown on the last message only, once it is done. */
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
      className="mt-1 flex items-center gap-1 text-xs text-muted-foreground"
    >
      <ActionBarPrimitive.Copy aria-label="Copy response" className={actionButton}>
        <AuiIf condition={(m) => m.message.isCopied}>
          <CheckIcon className="size-3.5" />
        </AuiIf>
        <AuiIf condition={(m) => !m.message.isCopied}>
          <CopyIcon className="size-3.5" />
        </AuiIf>
      </ActionBarPrimitive.Copy>
      <ActionBarPrimitive.Reload aria-label="Regenerate response" className={actionButton}>
        <RefreshCwIcon className="size-3.5" />
      </ActionBarPrimitive.Reload>
      {llmName ? <span className="ml-2">LLM: {llmName}</span> : null}
      {duration ? <span className="ml-2">Took {duration}</span> : null}
    </ActionBarPrimitive.Root>
  );
}

export default function AssistantMessage() {
  return (
    <MessagePrimitive.Root className="py-2">
      <MessagePrimitive.GroupedParts groupBy={groupBy}>
        {({ part, children }) => {
          if (part.type === "group-reasoning") {
            return <ReasoningGroup running={part.status.type === "running"}>{children}</ReasoningGroup>;
          }
          if (part.type === "text" || part.type === "reasoning") return <MarkdownText />;
          if (part.type === "tool-call") return <ToolCall part={part} />;
          return null;
        }}
      </MessagePrimitive.GroupedParts>
      <BranchPicker />
      <Actions />
    </MessagePrimitive.Root>
  );
}
