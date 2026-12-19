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
  ReasoningText,
  ReasoningTrigger,
} from "../assistant-ui/elements/reasoning";
import { Reasoning, ReasoningRoot } from "../assistant-ui/elements/reasoning.aui";
import { ToolCall as ToolCallTrace } from "../assistant-ui/elements/tool-call";
import { ghostButton, inkButton } from "../assistant-ui/elements/surfaces";
import { cn } from "@/lib/utils";
import { getRunDuration, subscribeToRunDuration } from "../../lib/runDuration";
import { getSelectedLlm, subscribeToSelectedLlm } from "../../lib/selectedLlm";
import { fetchLlmName } from "../../services/api";
import { formatDuration } from "../../utils/formatDuration";
import { isPendingApproval } from "../../utils/approvals";
import { StreamedText } from "../assistant-ui/elements/streamed-text";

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

function toJsonText(value) {
  return typeof value === "string" ? value : JSON.stringify(value, null, 2);
}

/** One tool call: the collapsed request/result trace, then the model used and the registered result card below it. */
function ToolCall({ part }) {
  const [open, setOpen] = useState(false);
  const parsed = parseToolResult(part.result);
  const modelUsed = parsed?.model_used;
  const card = part.toolUI && !isRefused(part.result) ? part.toolUI : null;
  const toolName = part.toolName ?? "tool";

  return (
    <div className="my-2 space-y-2">
      {isPendingApproval(part.approval) ? (
        <div role="group" aria-label={`Approve ${toolName}`} className="flex items-center gap-2 text-sm">
          <span>{part.approval.prompt ?? `Allow ${toolName}?`}</span>
          <button type="button" className={cn(inkButton, "rounded-full px-3 py-1")} onClick={() => part.respondToApproval({ approved: true })}>
            Allow
          </button>
          <button type="button" className={cn(ghostButton, "px-3 py-1")} onClick={() => part.respondToApproval({ approved: false })}>
            Deny
          </button>
        </div>
      ) : null}
      <ToolCallTrace
        label={toolName}
        activeLabel={toolName}
        query=""
        request={toJsonText(part.args ?? {})}
        result={part.result === undefined ? "" : toJsonText(parsed ?? part.result)}
        running={part.result === undefined}
        failed={isRefused(part.result)}
        open={open}
        onOpenChange={setOpen}
      />
      {card && modelUsed ? (
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Model used: <strong>{modelUsed.name}</strong>
          {[modelUsed.modality, modelUsed.model_type].filter(Boolean).map((t) => ` · ${t}`)}
        </p>
      ) : null}
      {card}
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
      className="flex items-center gap-1 text-xs text-muted-foreground"
    >
      <BranchPickerPrimitive.Previous aria-label="Previous branch">‹</BranchPickerPrimitive.Previous>
      <BranchPickerPrimitive.Number />/<BranchPickerPrimitive.Count />
      <BranchPickerPrimitive.Next aria-label="Next branch">›</BranchPickerPrimitive.Next>
    </BranchPickerPrimitive.Root>
  );
}

export const actionButton = cn(ghostButton, "size-7");

/** Copy, regenerate, model name and run time. Shown on the last message only, once it is done. */
function Actions() {
  const [llmName, setLlmName] = useState(null);
  useEffect(() => {
    fetchLlmName().then(setLlmName);
  }, []);
  const pickedLlm = useSyncExternalStore(subscribeToSelectedLlm, getSelectedLlm);
  const messageId = useAuiState((s) => s.message.id);
  const durationMs = useSyncExternalStore(subscribeToRunDuration, () => getRunDuration(messageId));
  const duration = formatDuration(durationMs);

  return (
    <ActionBarPrimitive.Root
      hideWhenRunning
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
      {pickedLlm ?? llmName ? <span className="ml-2">LLM: {pickedLlm ?? llmName}</span> : null}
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
          if (part.type === "reasoning") return <Reasoning {...part} />;
          if (part.type === "text") {
            return <StreamedText text={part.text} running={part.status?.type === "running"} />;
          }
          if (part.type === "tool-call") return <ToolCall part={part} />;
          return null;
        }}
      </MessagePrimitive.GroupedParts>
      <BranchPicker />
      <Actions />
    </MessagePrimitive.Root>
  );
}
