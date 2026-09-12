import { useMemo } from "react";
import { AuiIf, MessagePrimitive, groupPartByType } from "@assistant-ui/react";
import { MessagePrimitive, groupPartByType, useMessage } from "@assistant-ui/react";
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
  const { tools, assistantMessage: { components = {} } = {} } = useThreadConfig();

  const toolsComponents = useMemo(
    () => ({
      by_name: !tools
        ? undefined
        : Object.fromEntries(
            tools.map((toolUi) => [toolUi.unstable_tool.toolName, toolUi.unstable_tool.render]),
          ),
      Fallback: components.ToolFallback,
    }),
    [components.ToolFallback, tools],
  );

  const Footer = components.Footer;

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
              const toolResult = part.result !== undefined
                ? (() => {
                    try {
                      return JSON.stringify(typeof part.result === "string" ? JSON.parse(part.result) : part.result, null, 2);
                    } catch {
                      return String(part.result);
                    }
                  })()
                : null;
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
                  {(part.args || toolResult) ? (
                    <details className="rounded border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400">
                      <summary className="cursor-pointer font-medium hover:text-slate-700 dark:hover:text-slate-200">
                        Tool call result
                      </summary>
                      <div className="mt-2">
                        <div className="font-semibold mb-1">Tool: {part.toolName}</div>
                        {part.args ? (
                          <pre className="overflow-x-auto whitespace-pre-wrap">
                            {JSON.stringify(part.args, null, 2)}
                          </pre>
                        ) : null}
                        {toolResult ? (
                          <>
                            <div className="font-semibold mt-2 mb-1">Result:</div>
                            <pre className="overflow-x-auto whitespace-pre-wrap break-all max-h-64">
                              {toolResult}
                            </pre>
                          </>
                        ) : null}
                      </div>
                    </details>
                  ) : null}
                  {part.toolUI}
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
