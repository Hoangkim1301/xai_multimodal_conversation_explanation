import { useRef, useState } from "react";

const ACCEPTED = ".csv,.txt";

export default function CsvUpload({ csvFile, onCsvFileSelect }) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef(null);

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
    if (file && ACCEPTED.split(",").some((ext) => file.name.toLowerCase().endsWith(ext))) {
      onCsvFileSelect(file);
    }
  }

  function handleFileChange(e) {
    const file = e.target.files[0];
    if (file) onCsvFileSelect(file);
  }

  return (
    <div className="space-y-1.5">
      <p className="text-xs font-semibold uppercase tracking-wide text-gray-500 dark:text-gray-400">
        Training Data (.csv)
      </p>
      <p className="text-[11px] leading-tight text-gray-400 dark:text-gray-500">
        Optionally upload the training CSV. It is used to prefill metadata and
        is persisted as training data for the model.
      </p>
      <div
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-lg border-2 border-dashed p-3 text-center text-sm transition-colors ${
          dragging
            ? "border-green-400 bg-green-50 dark:border-green-500 dark:bg-green-950/40"
            : "border-gray-300 hover:border-green-300 dark:border-gray-600 dark:hover:border-green-500"
        }`}
      >
        {csvFile ? (
          <span className="font-medium text-green-700 dark:text-green-300">{csvFile.name}</span>
        ) : (
          <span className="text-gray-400 dark:text-gray-500">Drop training CSV here or click to browse</span>
        )}
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED}
          className="hidden"
          onChange={handleFileChange}
        />
      </div>
    </div>
  );
}
