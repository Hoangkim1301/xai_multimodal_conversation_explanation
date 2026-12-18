import { useAuiState } from "@assistant-ui/react";
import { toolkit } from "../toolkit";
import { findToolPart } from "./specState";

// The `ToolResult` catalog component: draws the registered card of an earlier tool call, with
// the tool's own result, so the numbers on screen are the tool's and never retyped by the model.
export default function ToolResultElement({ callId }) {
  const messages = useAuiState((s) => s.thread.messages);
  const part = findToolPart(messages, callId);
  if (!part) {
    return (
      <p className="text-sm text-muted-foreground" data-genui="tool-result-missing">
        No tool call with id {callId} in this conversation.
      </p>
    );
  }
  const Card = toolkit[part.toolName]?.render;
  if (!Card) {
    return (
      <p className="text-sm text-muted-foreground">
        {part.toolName} has no card; see its tool trace.
      </p>
    );
  }
  return (
    <Card
      args={part.args}
      result={part.result}
      artifact={part.artifact}
      toolName={part.toolName}
      toolCallId={part.toolCallId}
      status={part.status}
    />
  );
}
