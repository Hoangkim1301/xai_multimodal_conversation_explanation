# Image-Size-Agnostic Image Classifier Input Design

## Status

Approved design for implementation planning. This document covers arbitrary
uploaded image dimensions and model-specific input preprocessing. It does not
implement the change.

## Goal

Allow an uploaded image classifier to accept images with arbitrary dimensions
and aspect ratios within configured upload/resource limits. The application
must preprocess each image according to the selected model's input contract,
use the same tensor for prediction and image explanations, and clearly tell
the user when resizing, padding, color conversion, or normalization occurred.

## Non-goals

- Have the conversational LLM infer a model's tensor shape from the picture.
- Force every image model to use 32x32.
- Silently guess a spatial size or normalization when the model contract is
  unknown.
- Change the model artifact format or add support for arbitrary model
  architectures in this work.

## Design decisions

### 1. Model-specific preprocessing contract

Image-model upload metadata will gain an optional structured
`image_preprocessing` object. The first implementation supports:

```json
{
  "size": [32, 32],
  "color_mode": "rgb",
  "resize_mode": "letterbox",
  "pad_value": 0.0,
  "normalize_mean": [0.5, 0.5, 0.5],
  "normalize_std": [0.5, 0.5, 0.5]
}
```

`size` is `[height, width]`. `pad_value` is expressed in the raw `[0, 1]`
image range before normalization. `color_mode` is `rgb` or `grayscale`.
`resize_mode=letterbox` scales proportionally until the image fits inside the
target rectangle, then pads the remaining area. It does not crop or distort
the object. A later change may add explicit center-crop behavior, but it is
not part of this implementation.

The schema validates positive dimensions, a bounded maximum target pixel
count, supported channel counts, and matching normalization lengths. New
image-model uploads should require a target size and normalization when the
artifact does not provide reliable metadata. Architecture-based inference may
fill reliable values such as input channels, but must not invent spatial size
or normalization.

The existing internal `ModelRecord.preprocessing` dictionary remains the
runtime representation and remains persisted in `registry.json`. Existing
records with valid preprocessing continue to work. Records without a known
image contract receive a clear configuration error for image execution until
their metadata is completed; they must not silently run on an arbitrary raw
image shape.

### 2. Backend owns preprocessing

The agent selects the compatible model and image tool. The backend loads the
thread-owned original image and applies the selected model's preprocessing.
This keeps model behavior deterministic and prevents a language model from
performing or describing an unreliable transformation.

The image loader will:

1. Validate the decoded image and enforce file-size/pixel-count limits.
2. Convert to the configured color mode.
3. Proportionally resize to fit the configured target rectangle.
4. Add letterbox padding using the configured pad value.
5. Convert to a `(1, C, H, W)` tensor.
6. Apply per-channel normalization.

The loader will expose a backward-compatible `load_tensor()` API and a richer
variant returning an `ImageTransformInfo` object. The info records original
dimensions, resized dimensions, model dimensions, scale, padding on each
side, color conversion, normalization, and whether the input changed.

### 3. Agent knowledge and user disclosure

The shared model catalog injected into the agent prompt will include compact,
display-safe image contract fields: target size, color mode, resize policy,
and whether normalization is configured. This lets the agent know that one
model expects 32x32 while another expects a different size.

Image tool results will include a common `preprocessing_applied` payload, for
example:

```json
{
  "original_size": {"width": 640, "height": 480},
  "model_input_size": {"width": 32, "height": 32},
  "resize_applied": true,
  "resize_mode": "letterbox",
  "resized_content_size": {"width": 32, "height": 24},
  "padding": {"left": 0, "top": 4, "right": 0, "bottom": 4},
  "color_mode": "rgb",
  "normalization_applied": true
}
```

The system prompt will instruct the agent to mention this information in the
final response. The frontend will also render a deterministic preprocessing
notice beside image prediction/explanation results, so disclosure does not
depend solely on the LLM. If no transformation was needed, the notice can say
that the image already matched the model input contract.

### 4. Explanation coordinate handling

Grad-CAM, occlusion, and any future image explanation operate on the exact
preprocessed tensor sent to the model. The explanation renderer will use the
recorded transform to remove padding and map heatmaps back to the original
image dimensions for display. If a renderer cannot produce an original-space
overlay, it must label the visual as a model-input-space explanation and show
the padded input image; it must not imply that padded coordinates are original
image coordinates.

## Affected components

### Backend model metadata and catalog

- Extend `backend/src/models/metadata.py` with a validated image preprocessing
  schema.
- Extend upload metadata parsing and the model-upload form payload.
- Update `backend/src/models/loader.py` to normalize/persist the contract,
  retain reliable channel inference, and avoid unsafe size inference.
- Update `backend/src/models/catalog.py` and model summaries so the agent and
  UI receive the selected model's image input contract.

### Backend image loading and tools

- Extend `backend/src/models/instance_store.py` with letterbox preprocessing
  and transform information while keeping `load_tensor()` compatible.
- Update `get_prediction`, `get_local_explanation`, and `explain_why_not` to
  pass model preprocessing and attach the common disclosure payload.
- Keep model routing and thread-scoped attachment ownership unchanged.
- Keep `ImageExplainer`'s public explanation result contract compatible while
  adding the minimum internal data needed to project heatmaps to original
  coordinates.

### Frontend

- Add image preprocessing fields to the image-model metadata form.
- Determine image-model UI state from model modality/metadata, not only the
  `.pt` filename extension, so eager `.pkl` image classifiers receive the same
  form and behavior.
- Add a reusable preprocessing notice for prediction and explanation cards.
- Preserve the original uploaded image and make model-input-space versus
  original-space explanation visuals explicit.

## Data flow

```text
model upload metadata
        |
        v
validated per-model preprocessing -> registry.json -> model catalog/prompt
                                                        |
image attachment -> thread instance -> loader -> tensor + transform info
                                                        |
                                                        v
                                      prediction / Grad-CAM / occlusion
                                                        |
                                                        v
                               result + preprocessing_applied + visual
```

## Error handling

- Invalid image bytes, unsupported format, decompression-bomb dimensions, and
  resource-limit violations return a stable user-facing upload/execution
  error.
- Missing target size or incompatible normalization returns a configuration
  error naming the selected model and the missing fields.
- A missing thread attachment continues to produce the existing clarification
  behavior; the agent must not fabricate an image instance.
- A model/tool mismatch remains a routing validation error.
- Preprocessing metadata is display-safe; model paths, credentials, and
  internal prompts are never included in the disclosure payload.

## Verification plan

### Unit tests

- Letterbox landscape, portrait, square, tiny, and already-target-sized
  images.
- Correct output shape, channel conversion, pad placement, and normalization.
- Transform info reports original/content/padded dimensions accurately.
- Metadata validation accepts 32x32 and other target sizes and rejects invalid
  dimensions or channel/statistic mismatches.
- Heatmap projection removes padding and returns original-image coordinates.
- Existing `load_tensor()` callers retain their current return type.

### Backend/API integration tests

- Upload an image model with 32x32 metadata and classify non-32x32 images.
- Upload a second model with a different target size and verify the same
  source image is transformed according to the selected model, not the active
  model from another turn.
- Verify prediction, local explanation, and why-not all use identical
  preprocessing details.
- Verify preprocessing metadata survives registry save/restore.
- Verify missing metadata fails clearly and does not call the model.
- Verify thread replacement and thread isolation remain intact.

### Agent/frontend verification

- Confirm the model catalog exposes the selected model's target size.
- Confirm the final response and UI notice report resize/padding when applied.
- Confirm no notice claims cropping when the selected policy is letterbox.
- Confirm eager `.pkl` and TorchScript `.pt` image models use modality rather
  than extension-only UI detection.
- Run focused backend tests, the full backend suite, and the frontend build.
- Finish with `git diff --check`; live browser verification is required before
  claiming the user-visible flow works.

## Rollout and compatibility

Implement behind the existing image path without changing model routing or
thread ownership. Backfill metadata for known bundled/demo models. Do not
silently reinterpret old records: records with a valid stored contract use it,
and records lacking a contract are surfaced as needing image preprocessing
configuration. Keep the original file unchanged so users can download/view
the uploaded image and so transformations can be audited.

## Open implementation sequencing

1. Add and validate metadata/schema and catalog serialization.
2. Implement the pure letterbox transform and transform-info tests.
3. Integrate the loader with image tools and shared result payloads.
4. Add heatmap coordinate projection and visual tests.
5. Update upload UI and result notices.
6. Run focused, full, and browser verification; update backend/frontend
   documentation with the finalized metadata contract.
