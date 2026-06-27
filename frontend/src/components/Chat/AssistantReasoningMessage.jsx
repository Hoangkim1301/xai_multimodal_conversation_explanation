import { useMemo } from "react";
import { MessagePrimitive } from "@assistant-ui/react";
import {
  AssistantActionBar,
  AssistantMessage as DefaultAssistantMessage,
  BranchPicker,
  MessagePart,
  useThreadConfig,
} from "@assistant-ui/react-ui";
import AgentTrace from "./AgentTrace";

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
      <AgentTrace />
      <MessagePrimitive.Content
        components={{
          ...componentsProp,
          Text: componentsProp?.Text ?? components.Text ?? MessagePart.Text,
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