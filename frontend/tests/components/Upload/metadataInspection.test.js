import assert from "node:assert/strict";
import test from "node:test";

import { mergeInspectionSuggestions } from "../../../src/components/Upload/metadataInspection.js";
import * as metadataInspection from "../../../src/components/Upload/metadataInspection.js";

test("inspection suggestions populate untouched fields and preserve edited values", () => {
  const result = mergeInspectionSuggestions(
    { modelName: "manual-name", algorithm: "", targetClasses: "" },
    {
      fields: {
        model_name: { value: "filename-name", confidence: "high" },
        algorithm: { value: "RandomForestClassifier", confidence: "high" },
        target_classes: { value: ["low", "high"], confidence: "high" },
      },
    },
    new Set(["modelName"]),
  );

  assert.equal(result.values.modelName, "manual-name");
  assert.equal(result.values.algorithm, "RandomForestClassifier");
  assert.equal(result.values.targetClasses, "low, high");
  assert.equal(result.detectedFields.has("modelName"), false);
  assert.equal(result.detectedFields.has("algorithm"), true);
});

test("inspection suggestions convert feature specs and image preprocessing", () => {
  const result = mergeInspectionSuggestions(
    { featuresRaw: "", imageHeight: "", imageWidth: "", imageMean: "", imageStd: "" },
    {
      fields: {
        feature_specs: {
          value: [
            { name: "age", dtype: "float" },
            { name: "status", dtype: "category" },
          ],
          confidence: "high",
        },
        image_preprocessing: {
          value: {
            size: [28, 28],
            color_mode: "grayscale",
            pad_value: 0,
            normalize_mean: [0.1307],
            normalize_std: [0.3081],
          },
          confidence: "high",
        },
      },
    },
  );

  assert.equal(result.values.featuresRaw, "age:float, status:category");
  assert.equal(result.values.imageHeight, "28");
  assert.equal(result.values.imageWidth, "28");
  assert.equal(result.values.imageMean, "0.1307");
  assert.equal(result.values.imageStd, "0.3081");
  assert.equal(result.detectedFields.has("featuresRaw"), true);
  assert.equal(result.detectedFields.has("imagePreprocessing"), true);
});

test("unknown or empty suggestions do not fabricate values", () => {
  const result = mergeInspectionSuggestions(
    { algorithm: "", datasetName: "", targetClasses: "" },
    {
      fields: {
        algorithm: { value: "Pipeline", confidence: "unknown" },
        dataset_name: { value: null, confidence: "unknown" },
        target_classes: { value: [], confidence: "high" },
      },
    },
  );

  assert.equal(result.values.algorithm, "");
  assert.equal(result.values.datasetName, "");
  assert.equal(result.values.targetClasses, "");
  assert.equal(result.detectedFields.size, 0);
});

test("existing CSV-derived feature and target values remain authoritative", () => {
  const result = mergeInspectionSuggestions(
    { featuresRaw: "csv_feature:int", targetClasses: "csv-label" },
    {
      fields: {
        feature_specs: {
          value: [{ name: "model_feature", dtype: "float" }],
          confidence: "high",
        },
        target_classes: { value: ["model-label"], confidence: "high" },
      },
    },
  );

  assert.equal(result.values.featuresRaw, "csv_feature:int");
  assert.equal(result.values.targetClasses, "csv-label");
});

test("inspection replaces untouched image preprocessing defaults", () => {
  const result = mergeInspectionSuggestions(
    {
      imageColorMode: "rgb",
      imagePadValue: "0",
      imageHeight: "32",
      imageWidth: "32",
    },
    {
      fields: {
        image_preprocessing: {
          value: {
            size: [28, 28],
            color_mode: "grayscale",
            pad_value: 0.5,
          },
          confidence: "high",
        },
      },
    },
  );

  assert.equal(result.values.imageColorMode, "grayscale");
  assert.equal(result.values.imagePadValue, "0.5");
  assert.equal(result.values.imageHeight, "32");
  assert.equal(result.values.imageWidth, "32");
});

test("explicit image preprocessing edits remain authoritative", () => {
  const result = mergeInspectionSuggestions(
    { imageColorMode: "rgb", imagePadValue: "0" },
    {
      fields: {
        image_preprocessing: {
          value: { size: [28, 28], color_mode: "grayscale", pad_value: 0.5 },
          confidence: "high",
        },
      },
    },
    new Set(["imagePreprocessing"]),
  );

  assert.equal(result.values.imageColorMode, "rgb");
  assert.equal(result.values.imagePadValue, "0");
});

test("automatic image-mode detection preserves form state while manual transitions clear incompatible state", () => {
  assert.deepEqual(
    metadataInspection.getImageModeTransitionReset({
      previousImageModel: false,
      nextImageModel: true,
      imageModeTouched: false,
    }),
    { clearCsv: false, clearTabularFields: false, clearImagePreprocessing: false },
  );
  assert.deepEqual(
    metadataInspection.getImageModeTransitionReset({
      previousImageModel: false,
      nextImageModel: true,
      imageModeTouched: true,
    }),
    { clearCsv: true, clearTabularFields: true, clearImagePreprocessing: false },
  );
  assert.deepEqual(
    metadataInspection.getImageModeTransitionReset({
      previousImageModel: true,
      nextImageModel: false,
      imageModeTouched: true,
    }),
    { clearCsv: false, clearTabularFields: false, clearImagePreprocessing: true },
  );
});

test("delayed inspection cannot auto-enable image mode after manual selection", () => {
  assert.equal(
    metadataInspection.shouldAutoEnableImageMode({
      modality: "image",
      hasImageFile: false,
      imageModel: false,
      manualModeTouched: true,
    }),
    false,
  );
  assert.equal(
    metadataInspection.shouldAutoEnableImageMode({
      modality: "image",
      hasImageFile: false,
      imageModel: false,
      manualModeTouched: false,
    }),
    true,
  );
});

test("inspection does not repopulate fields cleared by a mode transition", () => {
  const result = mergeInspectionSuggestions(
    { featuresRaw: "", imageColorMode: "rgb", imagePadValue: "0" },
    {
      fields: {
        feature_specs: {
          value: [{ name: "model_feature", dtype: "float" }],
          confidence: "high",
        },
        image_preprocessing: {
          value: { size: [28, 28], color_mode: "grayscale", pad_value: 0.5 },
          confidence: "high",
        },
      },
    },
    new Set(["featuresRaw", "imagePreprocessing"]),
  );

  assert.equal(result.values.featuresRaw, "");
  assert.equal(result.values.imageColorMode, "rgb");
  assert.equal(result.values.imagePadValue, "0");
  assert.equal(result.detectedFields.has("featuresRaw"), false);
  assert.equal(result.detectedFields.has("imagePreprocessing"), false);
});

test("card fields override defaults while manual and CSV edits survive card changes", () => {
  const base = { modelName: "artifact", algorithm: "Hand edited", featuresRaw: "csv:int" };
  const edited = new Set(["algorithm", "featuresRaw", "trainingNotes"]);
  const card = {
    name: "Iris classifier", algorithm: "Tree", description: "Species predictor",
    training_notes: "Private note",
    dataset: { name: "Iris", target_classes: ["A", "B"], feature_specs: [{ name: "x" }] },
  };
  const fill = (metadata) => ({ ...base, ...metadataInspection.cardFormValues(metadata, edited) });
  assert.deepEqual(fill(card), {
    ...base, modelName: "Iris classifier", description: "Species predictor",
    datasetName: "Iris", targetClasses: "A, B",
  });
  assert.deepEqual(fill({ name: "Replacement" }), { ...base, modelName: "Replacement" });
  assert.deepEqual(fill(null), base);
});
