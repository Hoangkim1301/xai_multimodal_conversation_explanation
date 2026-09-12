import { useEffect, useRef, useState } from "react";
import { uploadModel, uploadTrainingData } from "../../services/api";

const DTYPES = ["float", "int", "category", "bool"];

function fileStem(file) {
  return file?.name?.replace(/\.[^.]+$/, "") ?? "";
}

function isImageModel(file) {
  return file?.name?.toLowerCase().endsWith(".pt");
}

function parseNumberList(value) {
  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean)
    .map(Number);
}

/** Parse a single CSV line, respecting double-quoted fields. */
function parseCSVLine(line) {
  const fields = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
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

/** Parse CSV text into { headers, rows } - rows is an array of string arrays. */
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
    ...new Set(rows.map((r) => r[targetIdx]?.trim()).filter(Boolean)),
  ];

  return { featureStr, targetClasses: uniqueTargets.join(", ") };
}

export default function MetadataForm({
  file,
  csvFile,
  imageMode,
  onImageModeChange,
  onCsvFileClear,
  onUploadSuccess,
}) {
  const imageFile = isImageModel(file);
  const imageModel = imageFile || Boolean(imageMode);

  const [modelName, setModelName] = useState("");
  const [algorithm, setAlgorithm] = useState("");
  const [datasetName, setDatasetName] = useState("");
  const [targetClasses, setTargetClasses] = useState("");
  const [featuresRaw, setFeaturesRaw] = useState("");
  const [imageHeight, setImageHeight] = useState("");
  const [imageWidth, setImageWidth] = useState("");
  const [imageColorMode, setImageColorMode] = useState("rgb");
  const [imagePadValue, setImagePadValue] = useState("0");
  const [imageMean, setImageMean] = useState("");
  const [imageStd, setImageStd] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (!file) return;
    setModelName(fileStem(file));
    if (imageModel) {
      onCsvFileClear?.();
      setFeaturesRaw("");
      setImageHeight("");
      setImageWidth("");
      setImageColorMode("rgb");
      setImagePadValue("0");
      setImageMean("");
      setImageStd("");
    }
  }, [file, imageModel, onCsvFileClear]);

  const csvRef = useRef(null);
  const [csvColumns, setCsvColumns] = useState([]);
  const [csvRows, setCsvRows] = useState([]);
  const [csvTargetCol, setCsvTargetCol] = useState("");

  useEffect(() => {
    if (!csvFile || imageModel) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const { headers, rows } = parseCSV(ev.target.result);
      if (headers.length === 0) return;
      setCsvColumns(headers);
      setCsvRows(rows);
      const defaultTarget = headers[headers.length - 1];
      applyTarget(headers, rows, defaultTarget);
      setDatasetName((current) => current || fileStem(csvFile));
    };
    reader.readAsText(csvFile);
  }, [csvFile, imageModel]);

  function applyTarget(headers, rows, targetCol) {
    const { featureStr, targetClasses: tc } = deriveFromTarget(headers, rows, targetCol);
    setFeaturesRaw(featureStr);
    setTargetClasses(tc);
    setCsvTargetCol(targetCol);
  }

  function handleCSVImport(e) {
    const importFile = e.target.files[0];
    if (!importFile) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      const { headers, rows } = parseCSV(ev.target.result);
      if (headers.length === 0) return;
      setCsvColumns(headers);
      setCsvRows(rows);
      applyTarget(headers, rows, headers[headers.length - 1]);
      setDatasetName((current) => current || fileStem(importFile));
    };
    reader.readAsText(importFile);
    e.target.value = "";
  }

  function handleTargetChange(newTarget) {
    applyTarget(csvColumns, csvRows, newTarget);
  }

  async function handleSubmit(e) {
    e.preventDefault();
    if (!file) {
      setError("Select a model file first.");
      return;
    }

    const finalDatasetName = datasetName.trim();
    if (!finalDatasetName) {
      setError("Dataset name is required.");
      return;
    }

    const featureSpecs = imageModel
      ? []
      : featuresRaw
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
          .map((s) => {
            const [name, dtype = "float"] = s.split(":").map((p) => p.trim());
            return { name, dtype: DTYPES.includes(dtype) ? dtype : "float" };
          });

    let imagePreprocessing;
    if (imageModel) {
      const height = Number(imageHeight);
      const width = Number(imageWidth);
      const padValue = Number(imagePadValue);
      if (!Number.isInteger(height) || !Number.isInteger(width) || height <= 0 || width <= 0) {
        setError("Image input height and width are required positive integers.");
        return;
      }
      if (height > 4096 || width > 4096) {
        setError("Image input dimensions must not exceed 4096 pixels.");
        return;
      }
      if (!Number.isFinite(padValue) || padValue < 0 || padValue > 1) {
        setError("Padding value must be a number between 0 and 1.");
        return;
      }

      const mean = parseNumberList(imageMean);
      const std = parseNumberList(imageStd);
      if (
        mean.some((value) => !Number.isFinite(value)) ||
        std.some((value) => !Number.isFinite(value))
      ) {
        setError("Normalization values must be comma-separated numbers.");
        return;
      }
      if (mean.length !== std.length) {
        setError("Enter both normalization mean and standard deviation, with matching lengths.");
        return;
      }
      if (std.some((value) => value === 0)) {
        setError("Normalization standard deviations must be non-zero.");
        return;
      }
      const expectedChannels = imageColorMode === "grayscale" ? 1 : 3;
      if (mean.length > 0 && mean.length !== expectedChannels) {
        setError(`Normalization values must contain ${expectedChannels} value(s) for ${imageColorMode}.`);
        return;
      }

      imagePreprocessing = {
        size: [height, width],
        color_mode: imageColorMode,
        resize_mode: "letterbox",
        pad_value: padValue,
        ...(mean.length > 0 ? { normalize_mean: mean, normalize_std: std } : {}),
      };
    }

    const metadata = {
      name: modelName.trim(),
      algorithm: algorithm.trim(),
      ...(imagePreprocessing ? { image_preprocessing: imagePreprocessing } : {}),
      dataset: {
        name: finalDatasetName,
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
      const modelId = result.model_id;

      if (csvFile && !imageModel) {
        try {
          await uploadTrainingData(modelId, csvFile);
        } catch (csvErr) {
          setError(
            `Model uploaded successfully, but training data upload failed: ${csvErr.message}. ` +
            "The model is registered; you can retry by uploading again."
          );
          setLoading(false);
          return;
        }
      }

      onUploadSuccess?.(result);
      onCsvFileClear?.();
      setModelName("");
      setAlgorithm("");
      setDatasetName("");
      setTargetClasses("");
      setFeaturesRaw("");
      setImageHeight("");
      setImageWidth("");
      setImageColorMode("rgb");
      setImagePadValue("0");
      setImageMean("");
      setImageStd("");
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
      <div className="space-y-3 rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-900">
        <div>
          <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
            Model name
          </label>
          <input
            type="text"
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            placeholder={imageModel ? "e.g. MNIST image model" : "e.g. Diabetes Classifier"}
            className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
          />
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
            Algorithm
          </label>
          <input
            type="text"
            value={algorithm}
            onChange={(e) => setAlgorithm(e.target.value)}
            placeholder={imageModel ? "e.g. MNISTNet" : "e.g. RandomForest"}
            className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
          />
        </div>

        <div>
          <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
            Dataset name *
          </label>
          <input
            type="text"
            value={datasetName}
            onChange={(e) => setDatasetName(e.target.value)}
            placeholder={imageModel ? "e.g. MNIST" : "e.g. Pima Indians Diabetes"}
            className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
          />
        </div>

        {file && (
          <label className="flex items-center gap-2 text-xs text-gray-600 dark:text-gray-300">
            <input
              type="checkbox"
              checked={imageModel}
              onChange={(e) => onImageModeChange?.(e.target.checked)}
              disabled={imageFile}
              className="rounded border-gray-300 text-blue-600 focus:ring-blue-400"
            />
            Treat this as an image classifier
          </label>
        )}

        {imageModel ? (
          <div className="space-y-2 rounded-lg border border-gray-200 bg-gray-50 p-3 dark:border-gray-700 dark:bg-gray-950">
            <p className="text-xs font-medium text-gray-600 dark:text-gray-300">
              Image model mode
            </p>
            <p className="text-[11px] leading-4 text-gray-500 dark:text-gray-400">
              No training CSV or tabular feature specs are needed for `.pt`
              image models. Describe the model input contract below so images
              can be resized with letterbox padding without cropping.
            </p>
            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
                  Input height *
                </label>
                <input
                  type="number"
                  min="1"
                  max="4096"
                  value={imageHeight}
                  onChange={(e) => setImageHeight(e.target.value)}
                  placeholder="e.g. 224"
                  className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
                  Input width *
                </label>
                <input
                  type="number"
                  min="1"
                  max="4096"
                  value={imageWidth}
                  onChange={(e) => setImageWidth(e.target.value)}
                  placeholder="e.g. 224"
                  className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
                />
              </div>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
                Color mode
              </label>
              <select
                value={imageColorMode}
                onChange={(e) => setImageColorMode(e.target.value)}
                className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
              >
                <option value="rgb">RGB (3 channels)</option>
                <option value="grayscale">Grayscale (1 channel)</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
                Padding value
              </label>
              <input
                type="number"
                min="0"
                max="1"
                step="0.01"
                value={imagePadValue}
                onChange={(e) => setImagePadValue(e.target.value)}
                placeholder="0"
                className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
              />
              <p className="mt-1 text-[11px] text-gray-500 dark:text-gray-400">
                Background value used in padded areas, from 0 (black) to 1 (white).
              </p>
            </div>
            <div className="space-y-2">
              <p className="text-[11px] text-gray-500 dark:text-gray-400">
                Optional normalization values in channel order. Leave both blank if the model does not normalize.
              </p>
              <input
                type="text"
                value={imageMean}
                onChange={(e) => setImageMean(e.target.value)}
                placeholder={imageColorMode === "grayscale" ? "Mean, e.g. 0.1307" : "Mean, e.g. 0.485, 0.456, 0.406"}
                className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
                aria-label="Image normalization mean"
              />
              <input
                type="text"
                value={imageStd}
                onChange={(e) => setImageStd(e.target.value)}
                placeholder={imageColorMode === "grayscale" ? "Std, e.g. 0.3081" : "Std, e.g. 0.229, 0.224, 0.225"}
                className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-900 dark:text-gray-100"
                aria-label="Image normalization standard deviation"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
                Class labels
              </label>
              <input
                type="text"
                value={targetClasses}
                onChange={(e) => setTargetClasses(e.target.value)}
                placeholder="e.g. 0, 1, 2, 3, 4, 5, 6, 7, 8, 9"
                className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
              />
            </div>
          </div>
        ) : (
          <div>
            <div className="flex items-center justify-between mb-1">
              <label className="block text-xs font-medium text-gray-600 dark:text-gray-300">
                Features{" "}
                <span className="font-normal text-gray-400 dark:text-gray-500">(name:dtype, ...)</span>
              </label>
              <button
                type="button"
                onClick={() => csvRef.current?.click()}
                className="text-xs text-blue-500 underline hover:text-blue-700 dark:text-blue-400 dark:hover:text-blue-300"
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

            {csvColumns.length > 0 && (
              <div className="mb-1.5 flex items-center gap-2 rounded border border-blue-100 bg-blue-50 px-2 py-1.5 dark:border-blue-800 dark:bg-blue-950/40">
                <span className="shrink-0 text-xs text-blue-700 dark:text-blue-300">Target column:</span>
                <select
                  value={csvTargetCol}
                  onChange={(e) => handleTargetChange(e.target.value)}
                  className="flex-1 rounded border border-blue-200 bg-white px-1.5 py-0.5 text-xs text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-blue-700 dark:bg-gray-950 dark:text-gray-100"
                >
                  {csvColumns.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
                <span className="shrink-0 text-xs text-blue-400 dark:text-blue-500">{csvColumns.length} cols</span>
              </div>
            )}
            <input
              type="text"
              value={featuresRaw}
              onChange={(e) => setFeaturesRaw(e.target.value)}
              placeholder="glucose:float, bmi:float, age:int"
              className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
            />
          </div>
        )}

        {imageModel ? null : (
          <div>
            <label className="mb-1 block text-xs font-medium text-gray-600 dark:text-gray-300">
              Target classes{" "}
              <span className="font-normal text-gray-400 dark:text-gray-500">(comma-separated)</span>
            </label>
            <input
              type="text"
              value={targetClasses}
              onChange={(e) => setTargetClasses(e.target.value)}
              placeholder="0, 1  or  negative, positive"
              className="w-full rounded border border-gray-300 bg-white px-2 py-1.5 text-sm text-gray-800 focus:outline-none focus:ring-1 focus:ring-blue-400 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-100"
            />
          </div>
        )}

        {error && (
          <p className="rounded bg-red-50 px-2 py-1 text-xs text-red-600 dark:bg-red-950/40 dark:text-red-400">{error}</p>
        )}
      </div>

      <button
        type="submit"
        disabled={loading || !file}
        className="w-full rounded bg-blue-600 px-3 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
      >
        {loading ? "Uploading..." : "Upload model"}
      </button>
    </form>
  );
}
