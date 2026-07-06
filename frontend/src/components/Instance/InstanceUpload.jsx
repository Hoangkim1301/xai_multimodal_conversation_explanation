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
              className="w-10 h-10 rounded object-cover border border-gray-200 shrink-0"
            />
          )}
          <div className="flex-1 min-w-0">
            <div className="flex items-center gap-1">
              <span className="text-[10px] font-mono text-gray-500 truncate">
                {instanceId}
              </span>
              <button
                onClick={copyInstanceId}
                className="text-[10px] text-blue-500 hover:text-blue-700 shrink-0 font-medium"
                title="Copy instance ID"
              >
                {copied ? "Copied!" : "Copy"}
              </button>
            </div>
            <p className="text-[10px] text-gray-400 leading-tight">
              Ask the agent about this image
            </p>
          </div>
          <button
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
            className="rounded-full bg-gray-100 p-1.5 text-gray-500 hover:bg-gray-200 transition-colors shrink-0"
            title="Upload another"
          >
            +
          </button>
        </div>
      ) : (
        <button
          onClick={() => inputRef.current?.click()}
          disabled={uploading}
          className="flex items-center gap-2 w-full rounded-lg border-2 border-dashed border-gray-300 px-3 py-2 text-xs text-gray-400 hover:border-blue-300 hover:text-blue-500 transition-colors"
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
