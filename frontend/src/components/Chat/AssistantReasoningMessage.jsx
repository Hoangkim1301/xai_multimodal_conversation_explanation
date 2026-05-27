import { useMemo, useState } from "react";
import {
  MessagePartPrimitive,
  MessagePrimitive,
  useMessagePartReasoning,
} from "@assistant-ui/react";
import {
  AssistantActionBar,
  AssistantMessage as DefaultAssistantMessage,
  BranchPicker,
  MessagePart,
  useThreadConfig,
} from "@assistant-ui/react-ui";

function ReasoningBlock() {
  const reasoning = useMessagePartReasoning();
  const [isOpen, setIsOpen] = useState(false);
  const hasReasoning = reasoning.text.trim().length > 0;

  if (!hasReasoning) {
    return null;
  }

  return (
    <div className="mb-3 rounded-xl border border-slate-200 bg-slate-50">
      <button
        type="button"
        className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium text-slate-700"
        onClick={() => setIsOpen((open) => !open)}
      >
        <span>Reasoning</span>
        <span className="text-xs uppercase tracking-[0.2em] text-slate-500">
          {isOpen ? "Hide" : "Show"}
        </span>
      </button>
      {isOpen ? (
        <div className="border-t border-slate-200 px-4 py-3 text-sm leading-6 text-slate-600">
          <MessagePartPrimitive.Text className="whitespace-pre-wrap" component="div" />
        </div>
      ) : null}
    </div>
  );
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
    <div className="aui-assistant-message-content" {...rest}>
      <MessagePrimitive.Content
        components={{
          ...componentsProp,
          Text: componentsProp?.Text ?? components.Text ?? MessagePart.Text,
          Reasoning: componentsProp?.Reasoning ?? ReasoningBlock,
          Empty: componentsProp?.Empty ?? components.Empty,
          tools: toolsComponents,
        }}
      />
      {Footer ? <Footer /> : null}
    </div>
  );
}

export default function AssistantReasoningMessage() {
  return (
    <DefaultAssistantMessage.Root>
      <DefaultAssistantMessage.Avatar />
      <AssistantReasoningContent />
      <BranchPicker />
      <AssistantActionBar />
    </DefaultAssistantMessage.Root>
  );
}