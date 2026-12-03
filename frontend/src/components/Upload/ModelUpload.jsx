import { useRef, useState } from "react";

export default function ModelUpload({ selectedFile, onFileSelect }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

  function isSupportedModelFile(file) {
    return file?.name?.toLowerCase().endsWith(".pkl") || file?.name?.toLowerCase().endsWith(".pt");
  }

  function handleDragOver(e) {
    e.preventDefault();
    setDragging(true);
  }

  function handleDragLeave() {
    setDragging(false);
  }

  function handleDrop(e) {
    e.preventDefault();
    setDragging(false);
    const file = e.dataTransfer.files[0];
    if (isSupportedModelFile(file)) {
      onFileSelect(file);
    }
  }

  function handleFileChange(e) {
    const file = e.target.files[0];
    if (isSupportedModelFile(file)) onFileSelect(file);
  }

  return (
    <div className="space-y-2">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Model (.pkl or TorchScript .pt)
      </p>
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-lg border-2 border-dashed p-4 text-center text-sm transition-colors ${
          dragging
             ? "border-blue-400 bg-blue-50 dark:border-blue-500 dark:bg-blue-950/40"
             : "border-gray-300 hover:border-blue-300 dark:border-gray-600 dark:hover:border-blue-500"
        }`}
      >
        {selectedFile ? (
          <span className="font-medium text-blue-700 dark:text-blue-300">{selectedFile.name}</span>
        ) : (
          <span className="text-gray-400 dark:text-gray-500">Drop .pkl/.pt here or click to browse</span>
        )}
        <input
          ref={inputRef}
          type="file"
          accept=".pkl,.pt"
          className="hidden"
          onChange={handleFileChange}
        />
      </div>
    </div>
  );
}
