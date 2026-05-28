import { useState } from "react";
import { uploadModel } from "../../services/api";

const DTYPES = ["float", "int", "category", "bool"];

export default function MetadataForm({ file, onUploadSuccess }) {
  const [modelName, setModelName] = useState("");
  const [algorithm, setAlgorithm] = useState("");
  const [datasetName, setDatasetName] = useState("");
  const [targetClasses, setTargetClasses] = useState("");
  const [featuresRaw, setFeaturesRaw] = useState("");  // "name:dtype, name:dtype, …"
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    if (!file) {
      setError("Select a .pkl file first.");
      return;
    }
    if (!modelName.trim()) {
      setError("Model name is required.");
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
          Model name *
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
        <label className="block text-xs font-medium text-gray-600 mb-1">
          Features{" "}
          <span className="text-gray-400 font-normal">(name:dtype, …)</span>
        </label>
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
