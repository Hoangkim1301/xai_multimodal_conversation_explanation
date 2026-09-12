import test from "node:test";
import assert from "node:assert/strict";

import { getPreprocessingNotice } from "./preprocessingNotice.js";

test("describes letterbox resize and padding", () => {
  assert.equal(
    getPreprocessingNotice({
      original_size: { width: 640, height: 480 },
      resized_content_size: { width: 32, height: 24 },
      model_input_size: { width: 32, height: 32 },
      resize_applied: true,
      resize_mode: "letterbox",
      padding: { left: 0, top: 4, right: 0, bottom: 4 },
      normalization_applied: false,
      visualization_space: "original",
    }, { visualization: true }),
    "Input image adapted for this model: resized from 640×480 to 32×24, then letterbox-padded to 32×32. The explanation is projected back onto the original image size.",
  );
});

test("reports an image that already matches the contract", () => {
  assert.equal(
    getPreprocessingNotice({
      original_size: { width: 32, height: 32 },
      model_input_size: { width: 32, height: 32 },
      resize_applied: false,
      padding: { left: 0, top: 0, right: 0, bottom: 0 },
      normalization_applied: false,
    }),
    "Image already matches the model input size (32×32); no resize or padding was applied.",
  );
});

test("does not describe a prediction as an explanation", () => {
  const notice = getPreprocessingNotice(
    {
      model_input_size: { width: 224, height: 224 },
      resize_applied: true,
      padding: { left: 0, top: 0, right: 0, bottom: 0 },
    },
    { visualization: false },
  );

  assert.doesNotMatch(notice, /explanation/i);
});

test("keeps projection wording for visual explanations", () => {
  const notice = getPreprocessingNotice(
    {
      model_input_size: { width: 224, height: 224 },
      resize_applied: true,
      padding: { left: 0, top: 0, right: 0, bottom: 0 },
      visualization_space: "original",
    },
    { visualization: true },
  );

  assert.match(notice, /explanation is projected back onto the original image/i);
});

test("reports normalization without claiming a crop", () => {
  const notice = getPreprocessingNotice({
    model_input_size: { width: 224, height: 224 },
    resize_applied: false,
    padding: { left: 0, top: 0, right: 0, bottom: 0 },
    normalization_applied: true,
  });

  assert.match(notice, /normalized for model inference/);
  assert.doesNotMatch(notice, /crop/i);
});

test("reports channel conversion", () => {
  assert.equal(
    getPreprocessingNotice({
      model_input_size: { width: 28, height: 28 },
      resize_applied: false,
      padding: { left: 0, top: 0, right: 0, bottom: 0 },
      color_mode: "grayscale",
      color_conversion_applied: true,
    }, { visualization: true }),
    "Input image adapted for this model: converted to grayscale. The explanation is shown in model-input space.",
  );
});
