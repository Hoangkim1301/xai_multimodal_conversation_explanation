import { useCallback, useEffect, useState } from "react";
import CsvUpload from "../Upload/CsvUpload";
import MetadataForm from "../Upload/MetadataForm";
import ModelList from "../Upload/ModelList";
import ModelUpload from "../Upload/ModelUpload";

/** "Models" tab: upload a model and manage the uploaded ones. */
export default function ModelsPanel() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [imageModelMode, setImageModelMode] = useState(false);
  const [csvFile, setCsvFile] = useState(null);
  const [modelRefresh, setModelRefresh] = useState(0);
  const isImageModel = imageModelMode;

  useEffect(() => {
    setImageModelMode(selectedFile?.name?.toLowerCase().endsWith(".pt") ?? false);
  }, [selectedFile]);

  function handleUploadSuccess() {
    setSelectedFile(null);
    setImageModelMode(false);
    setCsvFile(null);
    setModelRefresh((n) => n + 1);
  }

  const handleCsvFileClear = useCallback(() => setCsvFile(null), []);

  return (
    <div className="space-y-5">
      <section className="space-y-3">
        <div className="space-y-1">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {isImageModel ? "Upload image model (.pt)" : "Upload model (.pkl)"}
          </p>
          <p className="text-[11px] leading-4 text-muted-foreground/70">
            {isImageModel
              ? "Image models use a smaller metadata card and skip training CSV fields."
              : "Tabular and text models can import features from CSV and edit metadata below."}
          </p>
        </div>
        <ModelUpload selectedFile={selectedFile} onFileSelect={setSelectedFile} />
        {!isImageModel && <CsvUpload csvFile={csvFile} onCsvFileSelect={setCsvFile} />}
        <MetadataForm
          file={selectedFile}
          csvFile={csvFile}
          imageMode={imageModelMode}
          onImageModeChange={setImageModelMode}
          onCsvFileClear={handleCsvFileClear}
          onUploadSuccess={handleUploadSuccess}
        />
      </section>

      <section className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          Uploaded models
        </p>
        <ModelList refreshTrigger={modelRefresh} />
      </section>
    </div>
  );
}
