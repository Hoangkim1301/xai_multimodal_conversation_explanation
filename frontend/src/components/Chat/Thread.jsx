import { PencilIcon } from "lucide-react";
import {
  ActionBarPrimitive,
  AuiIf,
  ComposerPrimitive,
  MessagePrimitive,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import AssistantMessage, { BranchPicker, actionButton } from "./AssistantMessage";
import { cn } from "@/lib/utils";
import { ghostButton, inkButton } from "../assistant-ui/elements/surfaces";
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
      <div className="max-w-[80%] whitespace-pre-wrap wrap-anywhere rounded-2xl bg-blue-600 px-4 py-2 text-sm text-white">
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
      <ActionBarPrimitive.Root hideWhenRunning className="mt-1 flex items-center gap-1">
        <ActionBarPrimitive.Edit aria-label="Edit message" className={actionButton}>
          <PencilIcon className="size-3.5" />
        </ActionBarPrimitive.Edit>
      </ActionBarPrimitive.Root>
    </MessagePrimitive.Root>
  );
}

/** Stock edit composer shown in place of a user bubble while it is being edited. Send forks a branch. */
function UserEditComposer() {
  return (
    <MessagePrimitive.Root className="flex flex-col items-end py-2">
      <ComposerPrimitive.Root className="flex w-full max-w-[80%] flex-col gap-2 rounded-2xl bg-foreground/[0.04] p-2 dark:bg-foreground/[0.06]">
        <ComposerPrimitive.Input
          autoFocus
          className="min-h-11 w-full resize-none bg-transparent px-2 py-1 text-sm text-foreground outline-none"
        />
        <div className="flex justify-end gap-2">
          <ComposerPrimitive.Cancel className={cn(ghostButton, "px-3 py-1 text-sm")}>
            Cancel
          </ComposerPrimitive.Cancel>
          <ComposerPrimitive.Send className={cn(inkButton, "rounded-full px-3 py-1 text-sm")}>
            Save
          </ComposerPrimitive.Send>
        </div>
      </ComposerPrimitive.Root>
    </MessagePrimitive.Root>
  );
}

/** Chat area: welcome prompts when empty, the messages, and the composer pinned below. */
export default function Thread({ suggestions, Composer, emptyExtra }) {
  return (
    <ThreadPrimitive.Root className="flex h-full flex-col bg-background">
      <ThreadPrimitive.Viewport className="flex flex-1 flex-col overflow-y-auto px-4 pt-4">
        <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col">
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
              {emptyExtra}
            </EmptyState>
          </AuiIf>

          <ThreadPrimitive.Messages>
            {({ message }) =>
              message.role === "user" ? (
                message.composer.isEditing ? <UserEditComposer /> : <UserMessage />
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
