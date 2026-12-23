import { useCallback, useEffect, useState } from "react";
import { getModelScope, setModelScope } from "../../lib/modelScope";
import CsvUpload from "../Upload/CsvUpload";
import MetadataForm from "../Upload/MetadataForm";
import ModelList from "../Upload/ModelList";
import ModelUpload from "../Upload/ModelUpload";

/**
 * "Models" tab: the list of uploaded models, and a second view to add one.
 * The add view stays mounted while hidden, so a half-filled form survives going back.
 */
export default function ModelsPanel() {
  const [adding, setAdding] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [imageModelMode, setImageModelMode] = useState(false);
  const [csvFile, setCsvFile] = useState(null);
  const [modelRefresh, setModelRefresh] = useState(0);

  useEffect(() => {
    setImageModelMode(selectedFile?.name?.toLowerCase().endsWith(".pt") ?? false);
  }, [selectedFile]);

  function handleUploadSuccess(result) {
    // A new model is on, also when the user had switched others off.
    const scope = getModelScope();
    if (scope !== null) setModelScope([...scope, result.model_id]);
    setSelectedFile(null);
    setImageModelMode(false);
    setCsvFile(null);
    setModelRefresh((n) => n + 1);
    setAdding(false);
  }

  const handleCsvFileClear = useCallback(() => setCsvFile(null), []);

  return (
    <>
      <div hidden={adding} className="space-y-3">
        <div className="flex justify-end">
          <button
            type="button"
            onClick={() => setAdding(true)}
            className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-blue-700"
          >
            + Add model
          </button>
        </div>
        <ModelList refreshTrigger={modelRefresh} />
      </div>

      <section hidden={!adding} className="space-y-3">
        <button
          type="button"
          onClick={() => setAdding(false)}
          className="text-xs font-medium text-muted-foreground hover:text-foreground"
        >
          ← Back to models
        </button>
        <p className="text-xs text-muted-foreground">
          {imageModelMode
            ? "Image models use a smaller metadata card and need no training CSV."
            : "Tabular and text models can import features from CSV and edit metadata below."}
        </p>
        <ModelUpload selectedFile={selectedFile} onFileSelect={setSelectedFile} />
        {!imageModelMode && <CsvUpload csvFile={csvFile} onCsvFileSelect={setCsvFile} />}
        <MetadataForm
          file={selectedFile}
          csvFile={csvFile}
          imageMode={imageModelMode}
          onImageModeChange={setImageModelMode}
          onCsvFileClear={handleCsvFileClear}
          onUploadSuccess={handleUploadSuccess}
        />
      </section>
    </>
  );
}
