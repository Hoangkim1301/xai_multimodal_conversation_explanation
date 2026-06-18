import { useState, useRef } from "react";
import { uploadInstance } from "../../services/api";

export default function InstanceUpload({ onUploadSuccess }) {
  const [uploading, setUploading] = useState(false);
  const [preview, setPreview] = useState(null);
  const [instanceId, setInstanceId] = useState(null);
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

  return (
    <div className="flex items-center gap-2">
      <input
        ref={inputRef}
        type="file"
        accept="image/*,.txt,.csv"
        className="hidden"
        onChange={handleFile}
      />
      <button
        onClick={() => inputRef.current?.click()}
        disabled={uploading}
        className="rounded-full bg-gray-100 p-2 text-gray-500 hover:bg-gray-200 transition-colors"
        title="Upload image or text for explanation"
      >
        {uploading ? "..." : "+"}
      </button>
      {preview && (
        <img
          src={preview}
          alt="Uploaded"
          className="w-10 h-10 rounded object-cover border border-gray-200"
        />
      )}
      {instanceId && (
        <span className="text-xs text-gray-400 font-mono truncate max-w-[120px]">
          {instanceId.slice(0, 8)}...
        </span>
      )}
    </div>
  );
}
