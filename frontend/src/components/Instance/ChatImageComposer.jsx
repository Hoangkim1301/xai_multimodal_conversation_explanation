import { useEffect, useState } from "react";
import {
  AttachmentPrimitive,
  AuiIf,
  ComposerPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { ArrowUpIcon, PaperclipIcon, SquareIcon, XIcon } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  field,
  ghostButton,
  inkButton,
  paper,
} from "../assistant-ui/elements/surfaces";
import ContextRing from "../Chat/ContextRing";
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
      <span className="max-w-40 truncate text-xs font-medium text-foreground">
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
 * The chat composer, laid out as the assistant-ui composer element: a rounded surface with the
 * input on top and a toolbar below (attach on the left; model pill, send and stop on the right).
 * Text and attachments come from the runtime primitives. Images and documents (when the RAG UI
 * passes `DocumentChip`, see components/Rag/DocumentDraftChip.jsx) stage here and move into the
 * chat history on send.
 */
export default function ChatImageComposer({ DocumentChip = null }) {
  return (
    <ComposerPrimitive.Root className="w-full">
      <ComposerPrimitive.AttachmentDropzone
        className={cn(
          paper,
          "flex w-full flex-col gap-2 rounded-[24px] p-2.5 transition-colors data-[dragging=true]:border-dashed data-[dragging=true]:bg-blue-500/[0.04] dark:data-[dragging=true]:bg-blue-500/10",
        )}
      >
        <div className="flex flex-wrap gap-2 px-1 pt-1 empty:hidden">
          <ComposerPrimitive.Attachments>
            {() => <StagedAttachment DocumentChip={DocumentChip} />}
          </ComposerPrimitive.Attachments>
        </div>
        <ComposerPrimitive.Input
          autoFocus
          placeholder="Ask about this model, or attach an image…"
          className="placeholder:text-muted-foreground min-h-11 w-full resize-none bg-transparent px-3 py-2 text-[15px] text-foreground outline-none"
        />
        <div className="flex items-center justify-between">
          <ComposerPrimitive.AddAttachment
            aria-label="Add attachment"
            className={cn(ghostButton, "size-8 disabled:pointer-events-none disabled:opacity-30")}
          >
            <PaperclipIcon className="size-4" />
          </ComposerPrimitive.AddAttachment>
          <div className="flex items-center gap-1">
            <ContextRing />
            <ModelPicker />
            <AuiIf condition={(s) => !s.thread.isRunning}>
              <ComposerPrimitive.Send
                aria-label="Send message"
                className={cn(inkButton, "grid size-8 place-items-center rounded-full")}
              >
                <ArrowUpIcon className="size-4" />
              </ComposerPrimitive.Send>
            </AuiIf>
            <AuiIf condition={(s) => s.thread.isRunning}>
              <ComposerPrimitive.Cancel
                aria-label="Stop generating"
                className={cn(inkButton, "grid size-8 place-items-center rounded-full")}
              >
                <SquareIcon className="size-3 fill-current" />
              </ComposerPrimitive.Cancel>
            </AuiIf>
          </div>
        </div>
      </ComposerPrimitive.AttachmentDropzone>
    </ComposerPrimitive.Root>
  );
}
