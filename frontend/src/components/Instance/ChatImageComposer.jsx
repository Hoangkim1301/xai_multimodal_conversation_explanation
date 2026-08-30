import { useEffect, useRef, useState } from "react";
import {
  ComposerPrimitive,
  ThreadPrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  deleteThreadInstance,
  getThreadInstance,
  threadInstanceContentUrl,
  uploadInstance,
} from "../../services/api";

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
 * A persistent, server-owned image attachment for the active LangGraph thread.
 * It deliberately does not use AssistantUI's per-message attachment adapter.
 */
export default function ChatImageComposer() {
  const aui = useAui();
  const threadId = useAuiState((state) => state.threadListItem.remoteId);
  const [attachment, setAttachment] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    setPreviewUrl((url) => {
      if (url) URL.revokeObjectURL(url);
      return null;
    });

    if (!threadId) {
      setAttachment(null);
      setLoading(false);
      setError(null);
      return () => {
        cancelled = true;
      };
    }

    setLoading(true);
    setError(null);
    getThreadInstance(threadId)
      .then((result) => {
        if (!cancelled) setAttachment(result?.type === "image" ? result : null);
      })
      .catch((err) => {
        if (!cancelled) {
          setAttachment(null);
          setError(err.message);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [threadId]);

  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Choose an image file (PNG, JPG, BMP, or WebP).");
      return;
    }

    setUploading(true);
    setError(null);
    try {
      const initialized = await aui.threadListItem().initialize();
      const result = await uploadInstance(file, initialized.remoteId);
      const nextPreview = URL.createObjectURL(file);
      setPreviewUrl((url) => {
        if (url) URL.revokeObjectURL(url);
        return nextPreview;
      });
      setAttachment({
        ...result,
        mime_type: file.type,
      });
    } catch (err) {
      setError(err.message || "Could not upload the image.");
    } finally {
      setUploading(false);
    }
  }

  async function handleRemove() {
    if (!threadId) return;
    setUploading(true);
    setError(null);
    try {
      await deleteThreadInstance(threadId);
      setAttachment(null);
      setPreviewUrl((url) => {
        if (url) URL.revokeObjectURL(url);
        return null;
      });
    } catch (err) {
      setError(err.message || "Could not remove the image.");
    } finally {
      setUploading(false);
    }
  }

  const serverPreview = attachment && threadId
    ? threadInstanceContentUrl(threadId)
    : null;
  const imagePreview = previewUrl || serverPreview;
  const attachmentLabel = uploading
    ? "Uploading image…"
    : loading
      ? "Loading chat image…"
      : attachment
        ? "Current image for this chat"
        : "Attach one image for this chat";

  return (
    <ComposerPrimitive.Root className="aui-composer-root relative w-full border border-gray-200 bg-white shadow-sm dark:border-gray-700 dark:bg-gray-900">
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/bmp,image/webp"
        className="hidden"
        onChange={handleFileChange}
      />

      {(attachment || uploading || loading || error) && (
        <div className="mx-2 mt-2 flex items-center gap-2 rounded-md border border-slate-200 bg-slate-50 px-2 py-1.5 dark:border-slate-700 dark:bg-slate-900">
          {imagePreview ? (
            <img
              src={imagePreview}
              alt={attachment?.original_name || "Current chat attachment"}
              className="h-9 w-9 rounded object-cover ring-1 ring-slate-200 dark:ring-slate-700"
            />
          ) : (
            <div className="flex h-9 w-9 items-center justify-center rounded bg-blue-50 text-blue-600 dark:bg-blue-950/40 dark:text-blue-400">
              <AttachmentIcon />
            </div>
          )}
          <div className="min-w-0 flex-1">
            <p className="truncate text-[11px] font-medium text-slate-700 dark:text-slate-200">
              {attachment?.original_name || attachmentLabel}
            </p>
            <p className={`text-[10px] ${error ? "text-red-600 dark:text-red-400" : "text-slate-400 dark:text-slate-500"}`}>
              {error || attachmentLabel}
            </p>
          </div>
          {attachment && !uploading && (
            <button
              type="button"
              onClick={handleRemove}
              className="rounded p-1 text-slate-400 transition-colors hover:bg-red-50 hover:text-red-600 dark:text-slate-500 dark:hover:bg-red-950/40 dark:hover:text-red-400"
              title="Remove image from this chat"
              aria-label="Remove image from this chat"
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
          disabled={uploading}
          className="mb-0.5 rounded-md p-2 text-slate-500 transition-colors hover:bg-blue-50 hover:text-blue-600 dark:text-slate-400 dark:hover:bg-blue-950/40 dark:hover:text-blue-400 disabled:cursor-not-allowed disabled:opacity-45"
          title={attachment ? "Replace chat image" : "Attach image"}
          aria-label={attachment ? "Replace chat image" : "Attach image"}
        >
          <AttachmentIcon />
        </button>
        <ComposerPrimitive.Input
          autoFocus
          disabled={uploading}
          placeholder="Ask about this model or attached image…"
          className="aui-composer-input min-h-[36px] min-w-0 flex-1 resize-none bg-transparent px-1 py-2 text-sm text-gray-800 placeholder:text-gray-400 dark:text-gray-100 dark:placeholder:text-gray-500"
        />
        <ThreadPrimitive.If running={false}>
          <ComposerPrimitive.Send asChild>
            <button
              type="submit"
              disabled={uploading}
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
