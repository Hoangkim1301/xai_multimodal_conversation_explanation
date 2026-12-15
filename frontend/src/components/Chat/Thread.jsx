import { AuiIf, MessagePrimitive, ThreadPrimitive } from "@assistant-ui/react";
import AssistantMessage, { BranchPicker } from "./AssistantMessage";
import RunningIndicator from "./RunningIndicator";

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
    <ThreadPrimitive.Root className="flex h-full flex-col bg-page">
      <ThreadPrimitive.Viewport className="flex flex-1 flex-col overflow-y-auto px-4 pt-4">
        <div className="mx-auto flex w-full max-w-3xl flex-1 flex-col">
          <AuiIf condition={(s) => s.thread.isEmpty}>
            <div className="my-auto space-y-3 text-center">
              <h2 className="text-lg font-semibold text-strong">
                How can I help?
              </h2>
              <div className="flex flex-wrap justify-center gap-2">
                {suggestions.map(({ text, prompt }) => (
                  <ThreadPrimitive.Suggestion
                    key={prompt}
                    prompt={prompt}
                    send
                    className="rounded-full border border-line px-3 py-1.5 text-sm text-body hover:bg-subtle"
                  >
                    {text}
                  </ThreadPrimitive.Suggestion>
                ))}
              </div>
            </div>
          </AuiIf>

          <ThreadPrimitive.Messages>
            {({ message }) => (message.role === "user" ? <UserMessage /> : <AssistantMessage />)}
          </ThreadPrimitive.Messages>

          <AuiIf condition={(s) => s.thread.isRunning}>
            <RunningIndicator />
          </AuiIf>

          <ThreadPrimitive.ViewportFooter className="sticky bottom-0 z-10 mt-auto bg-page pb-4 pt-2">
            <Composer />
          </ThreadPrimitive.ViewportFooter>
        </div>
      </ThreadPrimitive.Viewport>
    </ThreadPrimitive.Root>
  );
}
