import { useEffect, useRef, useState } from "react";
import { uploadModel } from "../../services/api";

const DTYPES = ["float", "int", "category", "bool"];

/** Parse a single CSV line, respecting double-quoted fields. */
function parseCSVLine(line) {
  const fields = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      // Handle escaped quotes ("")
      if (inQuotes && line[i + 1] === '"') { current += '"'; i++; }
      else inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      fields.push(current.trim());
      current = "";
    } else {
      current += ch;
    }
  }
  fields.push(current.trim());
  return fields;
}

/** Detect dtype from a sample of string values across multiple rows. */
function detectDtypeFromSample(values) {
  const nonEmpty = values.filter((v) => v !== "" && v !== null && v !== undefined);
  if (nonEmpty.length === 0) return "float";
  const lower = nonEmpty.map((v) => String(v).toLowerCase());
  if (lower.every((v) => ["true", "false"].includes(v))) return "bool";
  if (nonEmpty.every((v) => !isNaN(Number(v)))) {
    return nonEmpty.every((v) => Number.isInteger(Number(v))) ? "int" : "float";
  }
  return "category";
}

/** Parse CSV text into { headers, rows } — rows is an array of string arrays. */
function parseCSV(text) {
  const lines = text.split(/\r?\n/).filter((l) => l.trim());
  if (lines.length === 0) return { headers: [], rows: [] };
  const headers = parseCSVLine(lines[0]);
  const rows = lines.slice(1).map((l) => parseCSVLine(l));
  return { headers, rows };
}

/** Given headers, rows, and a chosen target column, build featuresRaw and targetClasses. */
function deriveFromTarget(headers, rows, targetCol) {
  const targetIdx = headers.indexOf(targetCol);
  const featureCols = headers.filter((_, i) => i !== targetIdx);

  const featureStr = featureCols
    .map((name) => {
      const colIdx = headers.indexOf(name);
      const sample = rows.slice(0, 10).map((r) => r[colIdx] ?? "");
      return `${name}:${detectDtypeFromSample(sample)}`;
    })
    .join(", ");

  const uniqueTargets = [
    ...new Set(
      rows.map((r) => r[targetIdx]?.trim()).filter(Boolean)
    ),
  ];

  return { featureStr, targetClasses: uniqueTargets.join(", ") };
}

export default function MetadataForm({ file, onUploadSuccess }) {
  const [modelName, setModelName] = useState("");
  const [algorithm, setAlgorithm] = useState("");
  const [datasetName, setDatasetName] = useState("");
  const [targetClasses, setTargetClasses] = useState("");
  const [featuresRaw, setFeaturesRaw] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Auto-fill model name from file name
  useEffect(() => {
    if (file) {
      const stem = file.name.replace(/\.pkl$/i, "");
      setModelName(stem);
    }
  }, [file]);

  // CSV import state
  const csvRef = useRef(null);
  const [csvColumns, setCsvColumns] = useState([]);   // all detected columns
  const [csvRows, setCsvRows] = useState([]);          // parsed data rows
  const [csvTargetCol, setCsvTargetCol] = useState(""); // user-selected target

  function applyTarget(headers, rows, targetCol) {
    const { featureStr, targetClasses: tc } = deriveFromTarget(headers, rows, targetCol);
    setFeaturesRaw(featureStr);
    setTargetClasses(tc);
    setCsvTargetCol(targetCol);
  }

  function handleCSVImport(e) {
    const csvFile = e.target.files[0];
    if (!csvFile) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const { headers, rows } = parseCSV(ev.target.result);
      if (headers.length === 0) return;

      setCsvColumns(headers);
      setCsvRows(rows);

      // Default target = last column
      const defaultTarget = headers[headers.length - 1];
      applyTarget(headers, rows, defaultTarget);

      if (!datasetName) setDatasetName(csvFile.name.replace(/\.[^.]+$/, ""));
    };
    reader.readAsText(csvFile);
    e.target.value = "";
  }

  function handleTargetChange(newTarget) {
    applyTarget(csvColumns, csvRows, newTarget);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!file) {
      setError("Select a .pkl file first.");
      return;
    }
    if (!datasetName.trim()) {
      setError("Dataset name is required.");
      return;
    }

    // Parse "sepal_length:float, sepal_width:float, …" into FeatureSpec list
    const featureSpecs = featuresRaw
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map((s) => {
        const [name, dtype = "float"] = s.split(":").map((p) => p.trim());
        return { name, dtype: DTYPES.includes(dtype) ? dtype : "float" };
      });

    const metadata = {
      name: modelName.trim(),
      algorithm: algorithm.trim(),
      dataset: {
        name: datasetName.trim(),
        feature_specs: featureSpecs,
        target_classes: targetClasses
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
      },
    };

    setLoading(true);
    setError(null);
    try {
      const result = await uploadModel(file, metadata);
      onUploadSuccess?.(result);
      // Reset form
      setModelName("");
      setAlgorithm("");
      setDatasetName("");
      setTargetClasses("");
      setFeaturesRaw("");
      setCsvColumns([]);
      setCsvRows([]);
      setCsvTargetCol("");
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <div>
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Model name
        </label>
        <input
          type="text"
          value={modelName}
          onChange={(e) => setModelName(e.target.value)}
          placeholder="e.g. Diabetes Classifier"
          className="w-full rounded border border-gray-300 px-2 py-1.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-400"
        />
      </div>

      <div>
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Algorithm
        </label>
        <input
          type="text"
          value={algorithm}
          onChange={(e) => setAlgorithm(e.target.value)}
          placeholder="e.g. RandomForest"
          className="w-full rounded border border-gray-300 px-2 py-1.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-400"
        />
      </div>

      <div>
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Dataset name *
        </label>
        <input
          type="text"
          value={datasetName}
          onChange={(e) => setDatasetName(e.target.value)}
          placeholder="e.g. Pima Indians Diabetes"
          className="w-full rounded border border-gray-300 px-2 py-1.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-400"
        />
      </div>

      <div>
        <div className="flex items-center justify-between mb-1">
          <label className="block text-xs font-medium text-gray-600">
            Features{" "}
            <span className="text-gray-400 font-normal">(name:dtype, …)</span>
          </label>
          <button
            type="button"
            onClick={() => csvRef.current?.click()}
            className="text-xs text-blue-500 hover:text-blue-700 underline"
          >
            Import from CSV
          </button>
          <input
            ref={csvRef}
            type="file"
            accept=".csv"
            className="hidden"
            onChange={handleCSVImport}
          />
        </div>

        {/* Target column picker — shown after CSV is loaded */}
        {csvColumns.length > 0 && (
          <div className="flex items-center gap-2 mb-1.5 rounded bg-blue-50 border border-blue-100 px-2 py-1.5">
            <span className="text-xs text-blue-700 shrink-0">Target column:</span>
            <select
              value={csvTargetCol}
              onChange={(e) => handleTargetChange(e.target.value)}
              className="flex-1 rounded border border-blue-200 bg-white px-1.5 py-0.5 text-xs focus:outline-none focus:ring-1 focus:ring-blue-400"
            >
              {csvColumns.map((col) => (
                <option key={col} value={col}>{col}</option>
              ))}
            </select>
            <span className="text-xs text-blue-400 shrink-0">{csvColumns.length} cols</span>
          </div>
        )}
        <input
          type="text"
          value={featuresRaw}
          onChange={(e) => setFeaturesRaw(e.target.value)}
          placeholder="glucose:float, bmi:float, age:int"
          className="w-full rounded border border-gray-300 px-2 py-1.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-400"
        />
      </div>

      <div>
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Target classes{" "}
          <span className="text-gray-400 font-normal">(comma-separated)</span>
        </label>
        <input
          type="text"
          value={targetClasses}
          onChange={(e) => setTargetClasses(e.target.value)}
          placeholder="0, 1  or  negative, positive"
          className="w-full rounded border border-gray-300 px-2 py-1.5 text-sm focus:outline-none focus:ring-1 focus:ring-blue-400"
        />
      </div>

      {error && (
        <p className="text-xs text-red-600 bg-red-50 rounded px-2 py-1">{error}</p>
      )}

      <button
        type="submit"
        disabled={loading || !file}
        className="w-full rounded bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
      >
        {loading ? "Uploading…" : "Upload model"}
      </button>
    </form>
  );
}
