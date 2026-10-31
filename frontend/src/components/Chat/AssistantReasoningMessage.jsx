import { useSyncExternalStore } from "react";
import { AuiIf, MessagePrimitive, groupPartByType, useMessage } from "@assistant-ui/react";
import {
  AssistantActionBar,
  AssistantMessage as DefaultAssistantMessage,
  BranchPicker,
  MessagePart,
  useThreadConfig,
} from "@assistant-ui/react-ui";
import {
  Reasoning,
  ReasoningRoot,
  ReasoningTrigger,
  ReasoningContent,
  ReasoningText,
} from "../assistant-ui/reasoning";
import { getRunDuration, subscribeToRunDuration } from "../../lib/runDuration";
import { formatDuration } from "../../utils/formatDuration";
import StepIndicator from "./StepIndicator";

function parseToolResult(result) {
  if (typeof result === "object" && result !== null) return result;
  if (typeof result !== "string") return null;

  try {
    return JSON.parse(result);
  } catch {
    return null;
  }
}

function AssistantReasoningContent({ components: componentsProp, ...rest }) {
  const { assistantMessage: { components = {} } = {} } = useThreadConfig();

  const Footer = components.Footer;
  const ToolFallbackComponent = components.ToolFallback;

  return (
    <div
      className="aui-assistant-message-content !col-span-3 !col-start-1 !max-w-none"
      {...rest}
    >
      <AuiIf condition={(s) => s.thread.isRunning && s.message.isLast}>
        <div className="mb-2 flex items-center">
          <StepIndicator inline />
        </div>
      </AuiIf>
        <MessagePrimitive.GroupedParts
          groupBy={groupPartByType({
            reasoning: ["group-chainOfThought", "group-reasoning"],
            // Tool UIs are user-facing results, so keep them in the message
            // flow instead of hiding them behind the reasoning accordion.
            "tool-call": [],
          })}
        >
        {({ part, children }) => {
          switch (part.type) {
            case "group-chainOfThought": {
              const running = part.status.type === "running";
              return (
                <ReasoningRoot streaming={running}>
                  {({ isOpen, isPreview }) => (
                    <>
                      <ReasoningTrigger active={running} />
                      {isOpen ? (
                        <ReasoningContent>
                          <ReasoningText>{children}</ReasoningText>
                        </ReasoningContent>
                      ) : null}
                    </>
                  )}
                </ReasoningRoot>
              );
            }
            case "group-reasoning":
              return children;
            case "text": {
              const TextComponent = componentsProp?.Text ?? components.Text ?? MessagePart.Text;
              return <TextComponent />;
            }
            case "reasoning":
              return <Reasoning />;
            case "tool-call": {
              const resultData = parseToolResult(part.result);
              const modelUsed = resultData?.model_used;
              return (
                <div className="space-y-2 py-1">
                  {modelUsed && (
                    <div className="flex items-center gap-3 rounded-lg border border-indigo-100 bg-indigo-50/70 px-3 py-2 dark:border-indigo-800 dark:bg-indigo-950/40">
                      <span
                        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-indigo-600 text-xs font-bold text-white"
                        aria-hidden="true"
                      >
                        ML
                      </span>
                      <div className="min-w-0">
                        <p className="text-[10px] font-semibold uppercase tracking-wide text-indigo-500 dark:text-indigo-400">
                          Model used for this result
                        </p>
                        <p className="truncate text-sm font-semibold text-slate-800 dark:text-slate-100">
                          {modelUsed.name}
                        </p>
                        <p className="text-xs text-slate-500 dark:text-slate-400">
                          {[modelUsed.modality, modelUsed.model_type].filter(Boolean).join(" · ")}
                        </p>
                      </div>
                    </div>
                  )}
                  {part.toolUI ??
                    (ToolFallbackComponent ? <ToolFallbackComponent {...part} /> : null)}
                </div>
              );
            }
            default:
              return null;
          }
        }}
      </MessagePrimitive.GroupedParts>
      {Footer ? <Footer /> : null}
    </div>
  );
}

function AssistantMessageActions() {
  const llmName = useMessage((state) => state.metadata?.custom?.llm_name);
  const messageId = useMessage((state) => state.id);
  const durationMs = useSyncExternalStore(subscribeToRunDuration, () =>
    getRunDuration(messageId),
  );
  const durationLabel = formatDuration(durationMs);

  return (
    <div className="flex items-center gap-2">
      <AssistantActionBar />
      {typeof llmName === "string" && llmName.trim() ? (
        <span
          className="text-xs text-slate-400 dark:text-slate-500"
          title={`Language model: ${llmName}`}
        >
          LLM: {llmName}
        </span>
      ) : null}
      {durationLabel ? (
        <span
          className="text-xs text-slate-400 dark:text-slate-500"
          title="Time from sending the question to the final answer"
        >
          Took {durationLabel}
        </span>
      ) : null}
    </div>
  );
}

export default function AssistantReasoningMessage() {
  return (
    <DefaultAssistantMessage.Root>
      <AssistantReasoningContent />
      <BranchPicker />
      <AssistantMessageActions />
    </DefaultAssistantMessage.Root>
  );
}
