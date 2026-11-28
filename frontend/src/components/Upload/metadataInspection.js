const FIELD_MAP = {
  model_name: "modelName",
  algorithm: "algorithm",
  description: "description",
  training_notes: "trainingNotes",
  dataset_name: "datasetName",
  target_classes: "targetClasses",
  feature_specs: "featuresRaw",
};

function hasUsableValue(field) {
  if (!field || field.confidence === "unknown") return false;
  if (field.value === null || field.value === undefined || field.value === "") return false;
  return !Array.isArray(field.value) || field.value.length > 0;
}

function formatFeatureSpecs(value) {
  if (!Array.isArray(value)) return "";
  return value
    .filter((feature) => feature?.name)
    .map((feature) => `${feature.name}:${feature.dtype ?? "float"}`)
    .join(", ");
}

export function cardFormValues(metadata, editedFields) {
  const dataset = metadata?.dataset;
  const suggestions = {
    modelName: metadata?.name,
    algorithm: metadata?.algorithm,
    description: metadata?.description,
    trainingNotes: metadata?.training_notes,
    datasetName: dataset?.name,
    targetClasses: dataset?.target_classes?.join(", "),
    featuresRaw: formatFeatureSpecs(dataset?.feature_specs),
  };
  return Object.fromEntries(Object.entries(suggestions).filter(
    ([name, value]) => value && !editedFields.has(name),
  ));
}

function formatImagePreprocessing(value) {
  if (!value || !Array.isArray(value.size) || value.size.length !== 2) return {};
  return {
    imageHeight: String(value.size[0]),
    imageWidth: String(value.size[1]),
    imageColorMode: value.color_mode ?? "rgb",
    imagePadValue: String(value.pad_value ?? 0),
    imageMean: Array.isArray(value.normalize_mean) ? value.normalize_mean.join(", ") : "",
    imageStd: Array.isArray(value.normalize_std) ? value.normalize_std.join(", ") : "",
  };
}

function formatFieldValue(fieldName, value) {
  if (fieldName === "target_classes") {
    return Array.isArray(value) ? value.join(", ") : String(value);
  }
  if (fieldName === "feature_specs") return formatFeatureSpecs(value);
  return String(value);
}

export function getImageModeTransitionReset({
  previousImageModel,
  nextImageModel,
  imageModeTouched,
}) {
  if (previousImageModel === nextImageModel || !imageModeTouched) {
    return { clearCsv: false, clearTabularFields: false, clearImagePreprocessing: false };
  }
  if (nextImageModel) {
    return { clearCsv: true, clearTabularFields: true, clearImagePreprocessing: false };
  }
  return { clearCsv: false, clearTabularFields: false, clearImagePreprocessing: true };
}

export function shouldAutoEnableImageMode({
  modality,
  hasImageFile,
  imageModel,
  manualModeTouched,
}) {
  return modality === "image" && !hasImageFile && !imageModel && !manualModeTouched;
}

function shouldPreserveImageValue(fieldName, value, editedFields) {
  if (editedFields.has("imagePreprocessing")) return true;
  const current = String(value ?? "").trim();
  if (!current) return false;
  if (fieldName === "imageColorMode" && current === "rgb") return false;
  if (fieldName === "imagePadValue" && current === "0") return false;
  return true;
}

export function mergeInspectionSuggestions(currentForm, inspection, editedFields = new Set()) {
  const values = { ...currentForm };
  const detectedFields = new Set();
  const fields = inspection?.fields ?? {};

  for (const [inspectionName, formName] of Object.entries(FIELD_MAP)) {
    const field = fields[inspectionName];
    if (editedFields.has(formName) || String(values[formName] ?? "").trim()) continue;
    if (!hasUsableValue(field)) continue;

    const formatted = formatFieldValue(inspectionName, field.value);
    if (!formatted) continue;
    values[formName] = formatted;
    detectedFields.add(formName);
  }

  if (!editedFields.has("imagePreprocessing") && hasUsableValue(fields.image_preprocessing)) {
    const imageValues = formatImagePreprocessing(fields.image_preprocessing.value);
    for (const [name, value] of Object.entries(imageValues)) {
      if (!shouldPreserveImageValue(name, values[name], editedFields)) values[name] = value;
    }
    if (Object.keys(imageValues).length > 0) detectedFields.add("imagePreprocessing");
  }

  return { values, detectedFields };
}
