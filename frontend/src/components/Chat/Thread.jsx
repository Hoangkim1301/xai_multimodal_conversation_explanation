import { AuiIf, MessagePrimitive, ThreadPrimitive, useAui, useAuiState } from "@assistant-ui/react";
import AssistantMessage, { BranchPicker } from "./AssistantMessage";
import InterruptPrompt from "./InterruptPrompt";
import RunningIndicator from "./RunningIndicator";
import {
  EmptyState,
  EmptyStateGreeting,
  EmptyStateSuggestion,
  EmptyStateSuggestions,
} from "../assistant-ui/elements/empty-state";
import { ErrorState } from "../assistant-ui/elements/error-state";

function errorDetail(error) {
  if (typeof error === "string") return error;
  if (typeof error?.message === "string") return error.message;
  return "The run stopped before the answer was finished.";
}

/**
 * A failed run leaves its assistant message `incomplete` with reason `error`. Show a quiet banner
 * with Retry (reload of this turn). "Retrying" only while this newest message's run is in progress.
 */
function RunError() {
  const aui = useAui();
  const failed = useAuiState(
    (s) => s.message.status?.type === "incomplete" && s.message.status.reason === "error",
  );
  const error = useAuiState((s) =>
    s.message.status?.type === "incomplete" ? s.message.status.error : undefined,
  );
  const retrying = useAuiState((s) => s.message.isLast && s.thread.isRunning);
  if (!failed) return null;
  return (
    <div className="py-2">
      <ErrorState
        title="The reply failed"
        detail={errorDetail(error)}
        retrying={retrying}
        onRetry={() => aui.message.reload()}
      />
    </div>
  );
}

function UserMessage() {
  return (
    <MessagePrimitive.Root className="flex flex-col items-end py-2">
      <div className="max-w-[80%] whitespace-pre-wrap rounded-2xl bg-blue-600 px-4 py-2 text-sm text-white">
        <MessagePrimitive.Parts>
          {({ part }) => {
            if (part.type === "text") return part.text;
            if (part.type === "image") {
              return (
                <img
                  src={part.image}
                  alt="Uploaded attachment"
                  className="mb-2 max-h-60 max-w-xs rounded-lg object-contain"
                />
              );
            }
            return null;
          }}
        </MessagePrimitive.Parts>
      </div>
      <BranchPicker />
    </MessagePrimitive.Root>
  );
}

/** Chat area: welcome prompts when empty, the messages, and the composer pinned below. */
export default function Thread({ suggestions, Composer }) {
  return (
    <ThreadPrimitive.Root className="flex h-full flex-col bg-background">
      <ThreadPrimitive.Viewport className="flex flex-1 flex-col overflow-y-auto px-4 pt-4">
        <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col">
          <AuiIf condition={(s) => s.thread.isEmpty}>
            <EmptyState className="m-auto max-w-2xl">
              <EmptyStateGreeting className="text-foreground">How can I help?</EmptyStateGreeting>
              <Composer />
              <EmptyStateSuggestions>
                {suggestions.map(({ text, prompt }, index) => (
                  <ThreadPrimitive.Suggestion key={prompt} prompt={prompt} send asChild>
                    <EmptyStateSuggestion index={index}>{text}</EmptyStateSuggestion>
                  </ThreadPrimitive.Suggestion>
                ))}
              </EmptyStateSuggestions>
            </EmptyState>
          </AuiIf>

          <ThreadPrimitive.Messages>
            {({ message }) =>
              message.role === "user" ? (
                <UserMessage />
              ) : (
                <>
                  <AssistantMessage />
                  <RunError />
                </>
              )
            }
          </ThreadPrimitive.Messages>

          <AuiIf condition={(s) => s.thread.isRunning}>
            <RunningIndicator />
          </AuiIf>
          <InterruptPrompt />

          <AuiIf condition={(s) => !s.thread.isEmpty}>
            <ThreadPrimitive.ViewportFooter className="sticky bottom-0 z-10 mt-auto bg-background pb-4 pt-2">
              <Composer />
            </ThreadPrimitive.ViewportFooter>
          </AuiIf>
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
}
