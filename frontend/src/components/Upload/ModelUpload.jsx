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
      <p className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
        Model (.pkl or .pt)
      </p>
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-lg border-2 border-dashed p-4 text-center text-sm transition-colors ${
          dragging
            ? "border-blue-400 bg-blue-50"
            : "border-gray-300 hover:border-blue-300"
        }`}
      >
        {selectedFile ? (
          <span className="text-blue-700 font-medium">{selectedFile.name}</span>
        ) : (
          <span className="text-gray-400">Drop .pkl/.pt here or click to browse</span>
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
