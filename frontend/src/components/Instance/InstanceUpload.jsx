import { useState, useRef } from "react";
import { uploadInstance } from "../../services/api";

export default function InstanceUpload({ onUploadSuccess }) {
  const [uploading, setUploading] = useState(false);
  const [preview, setPreview] = useState(null);
  const [instanceId, setInstanceId] = useState(null);
  const [copied, setCopied] = useState(false);
  const inputRef = useRef(null);

  async function handleFile(e) {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploading(true);
    try {
      const result = await uploadInstance(file);
      setInstanceId(result.instance_id);
      if (result.type === "image") {
        const reader = new FileReader();
        reader.onload = (ev) => setPreview(ev.target.result);
        reader.readAsDataURL(file);
      }
      if (onUploadSuccess) onUploadSuccess(result);
    } catch (err) {
      console.error("Upload failed:", err);
    } finally {
      setUploading(false);
    }
  }

  async function copyInstanceId() {
    if (!instanceId) return;
    try {
      await navigator.clipboard.writeText(instanceId);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // clipboard not available
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <input
        ref={inputRef}
        type="file"
        accept="image/*,.txt,.csv"
        className="hidden"
        onChange={handleFile}
      />
      {instanceId ? (
        <div className="flex items-center gap-2">
          {preview && (
            <img
              src={preview}
              alt="Uploaded"
              className="h-10 w-10 shrink-0 rounded border border-gray-200 object-cover dark:border-gray-700"
            />
          )}
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-1">
              <span className="truncate font-mono text-[10px] text-gray-500 dark:text-gray-400">
                {instanceId}
              </span>
              <button
                onClick={copyInstanceId}
                className="shrink-0 text-[10px] font-medium text-blue-500 hover:text-blue-700 dark:text-blue-400 dark:hover:text-blue-300"
                title="Copy instance ID"
              >
                {copied ? "Copied!" : "Copy"}
              </button>
            </div>
            <p className="text-[10px] leading-tight text-gray-400 dark:text-gray-500">
              Ask the agent about this image
            </p>
          </div>
          <button
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
            className="shrink-0 rounded-full bg-gray-100 p-1.5 text-gray-500 transition-colors hover:bg-gray-200 dark:bg-gray-800 dark:text-gray-400 dark:hover:bg-gray-700"
            title="Upload another"
          >
            +
          </button>
        </div>
      ) : (
        <button
          onClick={() => inputRef.current?.click()}
          disabled={uploading}
          className="flex w-full items-center gap-2 rounded-lg border-2 border-dashed border-gray-300 px-3 py-2 text-xs text-gray-400 transition-colors hover:border-blue-300 hover:text-blue-500 dark:border-gray-600 dark:text-gray-500 dark:hover:border-blue-500 dark:hover:text-blue-400"
        >
          {uploading ? (
            <span>Uploading...</span>
          ) : (
            <>
              <span className="text-base leading-none">+</span>
              <span>Upload image or text</span>
            </>
          )}
        </button>
      )}
    </div>
  );
}
