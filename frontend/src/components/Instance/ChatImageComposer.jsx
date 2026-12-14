import { useEffect, useRef, useState } from "react";
import {
  ComposerPrimitive,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import { isAcceptedFile } from "../../utils/fileAccept.js";

const IMAGE_ACCEPT = "image/png,image/jpeg,image/bmp,image/webp";

function AttachmentIcon() {
  return (
    <svg viewBox="0 0 16 16" fill="none" aria-hidden="true" className="h-4 w-4">
      <path
        d="M5.25 8.75 9.4 4.6a2.1 2.1 0 1 1 2.97 2.97L7.1 12.84a3.35 3.35 0 0 1-4.74-4.74L7.1 3.36"
        stroke="currentColor"
        strokeWidth="1.35"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function RemoveIcon() {
  return (
    <svg viewBox="0 0 16 16" fill="none" aria-hidden="true" className="h-3.5 w-3.5">
      <path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </svg>
  );
}

/**
 * Per-turn composer using AssistantUI's AttachmentAdapter.
 * Images stage as a temporary draft chip and move into chat history on send.
 * With the document RAG UI loaded, `documentAccept` adds PDF/md/txt and `DocumentChip` renders
 * a staged document (see components/Rag/DocumentDraftChip.jsx).
 */
export default function ChatImageComposer({ documentAccept = "", DocumentChip = null }) {
  const aui = useAui();
  const threadId = useAuiState((state) => state.threadListItem.remoteId);
  const attachments = useAuiState((state) => state.composer.attachments);
  // Only a staged image with a real file counts as a draft. An empty or already-sent
  // attachment entry must not render the chip (it showed as an empty card during a run).
  const staged = attachments.filter(
    (item) => item?.file && item.status?.type !== "complete",
  );
  const draft = staged.length > 0 ? staged[staged.length - 1] : null;
  const [previewUrl, setPreviewUrl] = useState(null);
  const [attaching, setAttaching] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);
  const accept = [IMAGE_ACCEPT, documentAccept].filter(Boolean).join(",");
  const documentDraft = draft?.type === "document" && DocumentChip ? draft : null;

  useEffect(() => {
    setError(null);
  }, [threadId]);

  useEffect(() => {
    if (!draft?.file || draft.type !== "image") {
      setPreviewUrl(null);
      return undefined;
    }
    const url = URL.createObjectURL(draft.file);
    setPreviewUrl(url);
    return () => {
      URL.revokeObjectURL(url);
    };
  }, [draft?.id, draft?.file, draft?.type]);

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    if (!isAcceptedFile(file, accept)) {
      setError(
        documentAccept
          ? "Choose an image, PDF, Markdown or text file."
          : "Choose an image file (PNG, JPG, BMP, or WebP).",
      );
      return;
    }

    setAttaching(true);
    setError(null);
    try {
      await aui.composer().clearAttachments();
      await aui.composer().addAttachment(file);
    } catch (err) {
      setError(err.message || "Could not attach the image.");
    } finally {
      setAttaching(false);
    }
  }

  async function handleRemove() {
    if (!draft) return;
    setError(null);
    try {
      // 0.14's composer API has no per-id remove; the composer holds one draft at a time, so
      // clearing it removes that draft (and runs the adapter's remove, which cancels an unsent job).
      await aui.composer().clearAttachments();
    } catch (err) {
      setError(err.message || "Could not remove the image.");
    }
  }

  return (
    <ComposerPrimitive.Root className="aui-composer-root relative w-full border border-gray-200 bg-white shadow-sm dark:border-gray-700 dark:bg-gray-900">
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        className="hidden"
        onChange={handleFileChange}
      />

      {documentDraft && <DocumentChip attachment={documentDraft} onRemove={handleRemove} />}
      {documentDraft && error && (
        <p className="mx-2 mt-1 text-[10px] text-red-600 dark:text-red-400">{error}</p>
      )}

      {!documentDraft && (draft || error) && (
        <div className="mx-2 mt-2 flex items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-2 py-1.5 dark:border-slate-700 dark:bg-slate-900">
          {previewUrl ? (
            <img
              src={previewUrl}
              alt={draft?.name || "Staged chat image"}
              className="h-9 w-9 rounded object-cover ring-1 ring-slate-200 dark:ring-slate-700"
            />
          ) : (
            <div className="flex h-9 w-9 items-center justify-center rounded bg-blue-50 text-blue-600 dark:bg-blue-950/40 dark:text-blue-400">
              <AttachmentIcon />
            </div>
          )}
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-slate-700 dark:text-slate-200">
              {draft?.name || "Image attachment"}
            </p>
            <p className={`text-[10px] ${error ? "text-red-600 dark:text-red-400" : "text-slate-400 dark:text-slate-500"}`}>
              {error || "Attached to next message"}
            </p>
          </div>
          {draft && !attaching && (
            <button
              type="button"
              onClick={handleRemove}
              className="rounded p-1 text-slate-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:text-slate-500 dark:hover:bg-red-950/40 dark:hover:text-red-400"
              title="Remove staged image"
              aria-label="Remove staged image"
            >
              <RemoveIcon />
            </button>
          )}
        </div>
      )}

      <div className="flex w-full items-end gap-1 px-2 py-2">
        <button
          type="button"
          onClick={() => inputRef.current?.click()}
          disabled={attaching}
          className="mb-0.5 rounded-md p-2 text-slate-500 transition-colors hover:bg-blue-50 hover:text-blue-600 dark:text-slate-400 dark:hover:bg-blue-950/40 dark:hover:text-blue-400 disabled:cursor-not-allowed disabled:opacity-45"
          title={draft ? "Replace attachment" : documentAccept ? "Attach image or document" : "Attach image"}
          aria-label={draft ? "Replace attachment" : documentAccept ? "Attach image or document" : "Attach image"}
        >
          <AttachmentIcon />
        </button>
        <ComposerPrimitive.Input
          autoFocus
          disabled={attaching}
          placeholder={
            documentAccept
              ? "Ask about this model, or attach an image or document…"
              : "Ask about this model or attach an image…"
          }
          className="aui-composer-input min-h-[36px] min-w-0 flex-1 resize-none bg-transparent px-1 py-2 text-sm text-gray-800 placeholder:text-gray-400 dark:text-gray-100 dark:placeholder:text-gray-500"
        />
        <ThreadPrimitive.If running={false}>
          <ComposerPrimitive.Send asChild>
            <button
              type="submit"
              disabled={attaching}
              className="ml-auto mb-0.5 shrink-0 rounded-md bg-blue-600 px-3 py-2 text-xs font-medium text-white transition-colors hover:bg-blue-700 disabled:cursor-not-allowed disabled:bg-blue-300"
            >
              Send
            </button>
          </ComposerPrimitive.Send>
        </ThreadPrimitive.If>
        <ThreadPrimitive.If running>
          <ComposerPrimitive.Cancel asChild>
            <button
              type="button"
              className="ml-auto mb-0.5 shrink-0 rounded-md bg-slate-700 px-3 py-2 text-xs font-medium text-white hover:bg-slate-800 dark:bg-slate-600 dark:hover:bg-slate-500"
            >
              Stop
            </button>
          </ComposerPrimitive.Cancel>
        </ThreadPrimitive.If>
      </div>
    </ComposerPrimitive.Root>
  );
}
