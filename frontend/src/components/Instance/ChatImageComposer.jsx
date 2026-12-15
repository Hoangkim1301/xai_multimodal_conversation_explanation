import { useEffect, useState } from "react";
import {
  AttachmentPrimitive,
  AuiIf,
  ComposerPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { PaperclipIcon, XIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import { field, ghostButton, inkButton } from "../assistant-ui/elements/surfaces";
import ModelPicker from "../Chat/ModelPicker";

/** Object-URL preview of a staged image (the runtime attachment still holds the File). */
function ImageThumb() {
  const file = useAuiState((s) => s.attachment.file);
  const [url, setUrl] = useState(null);
  useEffect(() => {
    if (!file) return undefined;
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);
  return url ? <img src={url} alt="" className="size-7 rounded-md object-cover" /> : null;
}

function StagedAttachment({ DocumentChip }) {
  const aui = useAui();
  const attachment = useAuiState((s) => s.attachment);
  if (attachment.type === "document" && DocumentChip) {
    return <DocumentChip attachment={attachment} onRemove={() => aui.attachment.remove()} />;
  }
  return (
    <AttachmentPrimitive.Root
      className={cn(field, "flex items-center gap-2 rounded-xl py-1.5 ps-1.5 pe-2.5")}
    >
      {attachment.type === "image" ? <ImageThumb /> : null}
      <span className="max-w-40 truncate text-xs font-medium text-strong">
        <AttachmentPrimitive.Name />
      </span>
      <AttachmentPrimitive.Remove
        aria-label={`Remove ${attachment.name}`}
        className={cn(ghostButton, "size-5")}
      >
        <XIcon className="size-3" />
      </AttachmentPrimitive.Remove>
    </AttachmentPrimitive.Root>
  );
}

/**
 * The chat composer: text input plus image attachments (and documents when the RAG UI passes
 * `DocumentChip`, see components/Rag/DocumentDraftChip.jsx). The accepted types come from the
 * attachment adapters in `useXAIRuntime`; images move into the chat history on send.
 */
export default function ChatImageComposer({ DocumentChip = null }) {
  return (
    <ComposerPrimitive.Root className="w-full">
      <ComposerPrimitive.AttachmentDropzone className="rounded-xl border border-line bg-surface shadow-xs data-[dragging=true]:border-dashed data-[dragging=true]:bg-subtle">
        <div className="flex flex-wrap gap-2 px-2 pt-2 empty:hidden">
          <ComposerPrimitive.Attachments>
            {() => <StagedAttachment DocumentChip={DocumentChip} />}
          </ComposerPrimitive.Attachments>
        </div>
        <div className="flex w-full items-end gap-1 px-2 py-2">
          <ComposerPrimitive.AddAttachment
            aria-label="Add attachment"
            className={cn(ghostButton, "mb-0.5 size-8 shrink-0")}
          >
            <PaperclipIcon className="size-4" />
          </ComposerPrimitive.AddAttachment>
          <ComposerPrimitive.Input
            autoFocus
            placeholder="Ask about this model, or attach an image…"
            className="min-h-9 min-w-0 flex-1 resize-none bg-transparent px-1 py-2 text-sm text-strong placeholder:text-faint focus:outline-hidden"
          />
          <ModelPicker />
          <AuiIf condition={(s) => !s.thread.isRunning}>
            <ComposerPrimitive.Send
              className={cn(inkButton, "mb-0.5 shrink-0 rounded-full px-3.5 py-1.5 text-xs font-medium")}
            >
              Send
            </ComposerPrimitive.Send>
          </AuiIf>
          <AuiIf condition={(s) => s.thread.isRunning}>
            <ComposerPrimitive.Cancel
              className={cn(inkButton, "mb-0.5 shrink-0 rounded-full px-3.5 py-1.5 text-xs font-medium")}
            >
              Stop
            </ComposerPrimitive.Cancel>
          </AuiIf>
        </div>
      </ComposerPrimitive.AttachmentDropzone>
    </ComposerPrimitive.Root>
  );
}
