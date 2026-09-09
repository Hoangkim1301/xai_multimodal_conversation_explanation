# Image `.pt` Upload Support Plan

> For the next coding agent: the `uploads_temp/picture_model` bundle is the concrete
> target for this task. `predict.py` loads `mnist_model_scripted.pt` with
> `torch.jit.load(...)`, so this is a TorchScript image model path, not a pickle
> artifact.

## Goal

Allow users to upload image models in `.pt` format alongside the existing `.pkl`
classifier flow, then use the bundled MNIST-style sample image to smoke-test the
prediction path end to end. Keep the upload/registry design regression-ready so
future `.pt` or `.pkl` regression models can use the same pipeline with a
different `model_type`.

## Current State Snapshot

What the repo already does:

- `backend/src/api/routes/upload.py` only accepts `.pkl` files today.
- `backend/src/models/loader.py` deserializes with `pickle.load(...)` and
  `joblib.load(...)`; it does not have a `.pt` branch yet.
- `frontend/src/components/Upload/ModelUpload.jsx` only allows `.pkl` selection.
- `backend/src/agent/tools/prediction/tool.py` already has a separate image
  prediction path once a model is loaded.
- `backend/src/models/instance_store.py` already stores uploaded images and
  returns tensors for image prediction.
- `backend/src/models/metadata.py` already has `dataset.target_classes`, which
  is useful for models that do not expose `classes_` directly.

What the sample bundle suggests:

- `uploads_temp/picture_model/mnist_model_scripted.pt` is a scripted PyTorch
  model, so the right loader is likely `torch.jit.load(...)`.
- `uploads_temp/picture_model/mnist_digit_5.png` is a ready-made smoke-test
  instance for the upload/predict path.
- `uploads_temp/picture_model/predict.py` is an inference smoke script, not a
  training pipeline.

## Critical Risks To Avoid

- The new `.pt` loader must be used everywhere the registry restores models, not
  just during the initial upload request. If `restore_registry()` keeps the old
  pickle-only assumption, `.pt` models will disappear after a restart.
- TorchScript models still need a classifier-type signal. `get_prediction()`
  rejects any record whose `model_type` is not `"classifier"`, so the `.pt`
  path must either teach type detection to recognize TorchScript classifiers or
  otherwise persist `model_type="classifier"` for this artifact.
- TorchScript image models may not expose `classes_`, so the plan must define a
  clear fallback from metadata into the persisted `ModelRecord.classes` field.
  The chat tools read class labels from the record, not directly from metadata.
- The sample MNIST artifact expects grayscale 28x28 normalization, not the
  generic RGB tensor that `load_tensor()` currently returns. Image preprocessing
  must become model-specific or configurable, otherwise the smoke test will fail
  even if upload and restore succeed.
- The upload contract should separate `artifact format` from `task type`. A
  future regression model must not be forced into classifier-only assumptions in
  the loader, prediction tool, or metadata schema.
- The frontend upload widget has two entry paths: browse and drag-drop. Both
  must accept `.pt` or users will hit a silent mismatch even after the file
  picker is updated.

## Execution Plan

### Task 1: Lock down the supported `.pt` shape

- [ ] Confirm the picture model is TorchScript and not a raw training checkpoint.
- [ ] Decide whether the upload contract supports TorchScript `.pt` only, or a
      broader PyTorch checkpoint format.
- [ ] Prefer TorchScript `.pt` for this phase so the artifact stays self-contained
      and loadable without rebuilding the architecture.
- [ ] Document the expected input/output shape for the sample image model.

### Task 2: Extend backend model loading

- [ ] Update `POST /upload` to accept `.pt` as a valid extension.
- [ ] Add a loader branch for `.pt` that uses the PyTorch loader path instead of
      pickle/joblib.
- [ ] Update registry restoration to use the same extension-aware loading path so
      uploaded `.pt` models survive restart and process handoff.
- [ ] Keep `.pkl` behavior unchanged so existing tabular/text uploads do not regress.
- [ ] Teach the model-type detector or registry mapping to recognize TorchScript
      image classifiers as `model_type="classifier"` so the prediction tool will
      actually run.
- [ ] Keep the `model_type` contract explicit enough that a future regression
      model can persist `model_type="regressor"` without changing the upload
      flow or registry format.
- [ ] If the loaded model does not expose `classes_`, copy
      `dataset.target_classes` from metadata into the persisted `ModelRecord`
      before registration so prediction and info tools render class labels.
- [ ] Add a dedicated preprocessing path for the sample image model so
      `mnist_digit_5.png` is transformed to grayscale 28x28 with the expected
      normalization before inference.
- [ ] Decide how regression output should be rendered later so the UI does not
      assume every future `.pt` model produces class labels or probabilities.
- [ ] Add clear failure messages for invalid `.pt` files or unsupported torch
      artifact types.

### Task 3: Update the frontend upload experience

- [ ] Expand the model picker accept list from `.pkl` to `.pkl,.pt`.
- [ ] Update drag-and-drop validation to accept `.pt` files as well as the file
      input picker.
- [ ] Update the upload copy so users understand `.pt` is for image/TorchScript
      models.
- [ ] Keep the metadata form compatible with the existing model registry flow.
- [ ] Make sure the UI still reads naturally when the selected file is an image
      model instead of a tabular classifier.

### Task 4: Add regression tests

- [ ] Add a backend API test that uploads the sample `.pt` model successfully.
- [ ] Add a loader-level test that verifies the model is recognized as
      `framework="torch"` and `modality="image"`.
- [ ] Add a negative test for a malformed `.pt` file so failures are explicit.
- [ ] Re-run the existing `.pkl` upload tests to confirm backward compatibility.

### Task 5: Smoke-test the real image flow

- [ ] Upload the sample image model from `uploads_temp/picture_model`.
- [ ] Upload `mnist_digit_5.png` as an instance.
- [ ] Ask for a prediction and verify the result matches the expected digit or
      class label.
- [ ] Confirm the frontend shows the image prediction card without runtime errors.

## Definition of Done

- `.pkl` and `.pt` uploads both work through the same UI.
- The sample TorchScript image model is stored, registered, and recognized as
  `torch`/`image`.
- The sample image instance produces a valid prediction.
- Existing `.pkl` uploads still pass their current tests.

## Non-Goals

- Do not add support for arbitrary multi-file PyTorch training checkpoints.
- Do not change the XAI algorithms themselves in this task.
- Do not migrate the whole system away from `.pkl` for non-image models.
- Do not implement regression upload/prediction end to end in this task, but do
  keep the schema and loader paths ready for it.
