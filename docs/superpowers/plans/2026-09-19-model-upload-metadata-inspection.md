# Model Upload Metadata Inspection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add backend model inspection that pre-fills reliable upload metadata in the editable frontend form without registering the model before user confirmation.

**Architecture:** Add a pure backend inspection extractor over the existing extension-aware loader, expose it through `POST /upload/inspect` using a temporary file, and keep `POST /upload` as the only registration path. The frontend requests inspection after file selection, merges only non-empty suggestions into untouched fields, and displays a small editable `Detected` indicator.

**Tech Stack:** Python 3.10+, FastAPI, Pydantic v2, pickle/joblib, TorchScript, React 18, Vite, JavaScript, Node test runner.

## Global Constraints

- Preserve the project boundary: model loading and inspection stay in `backend/src/models`; FastAPI wiring stays in `backend/src/api`; UI changes stay in `frontend/src/components/Upload`.
- Use the existing extension-aware loader: `.pt` uses `torch.jit.load(..., map_location="cpu")`; `.pkl` uses `pickle.load()` with the existing joblib fallback.
- Do not register, persist, or activate a model during inspection.
- Treat pickle inspection as trusted-upload behavior; do not claim that temporary storage sandboxes pickle execution.
- Empty or uncertain metadata must remain editable and must not be fabricated as facts.
- Image preprocessing dimensions, color mode, padding, and normalization must not be inferred from architecture alone.
- Preserve CSV import as a valid source of feature and target metadata, with CSV choices taking precedence over automatic suggestions.
- Before modifying FastAPI code, fetch and check the current official FastAPI documentation required by the repository `AGENTS.md`.
- Run backend tests from `backend/`; run frontend tests/build from `frontend/`.
- Do not modify or stage the existing user change in `backend/src/agent/nodes.py`.

---

### Task 1: Build the backend inspection extractor

**Files:**
- Create: `backend/src/models/inspection.py`
- Create: `backend/tests/models/test_inspection.py`
- Read: `backend/src/models/loader.py`, `backend/src/models/metadata.py`, `backend/tests/models/test_loader.py`

**Interfaces:**
- Consumes: `loader.load_model(path: Path) -> ModelRecord` and the loaded model object.
- Produces: `InspectionField(value: Any | None, source: str, confidence: Literal["high", "medium", "low", "unknown"])` and `ModelInspection(model_type: str, framework: str, modality: str, fields: dict[str, InspectionField])`.
- Field keys: `model_name`, `algorithm`, `description`, `training_notes`, `dataset_name`, `feature_specs`, `target_classes`, and `image_preprocessing`.

- [ ] **Step 1: Fetch the current FastAPI documentation required by `AGENTS.md` and record the relevant upload-file/temp-file behavior in the implementation notes before touching the route.**

- [ ] **Step 2: Write failing extractor tests using real fixtures.**

  Add tests that create or reuse real sklearn models and the existing TorchScript fixture. Assert:

  ```python
  inspection = inspect_model(model_path)
  assert inspection.fields["target_classes"].value == ["0", "1", "2"]
  assert inspection.fields["target_classes"].confidence == "high"
  assert inspection.fields["algorithm"].value == "DecisionTreeClassifier"
  assert inspection.fields["description"].value is None
  assert inspection.fields["training_notes"].value is None
  ```

  Also assert that a generic TorchScript model does not invent image normalization metadata and that a filename fallback for `model_name`/`dataset_name` is marked with its documented confidence.

- [ ] **Step 3: Run the new tests and verify they fail for the expected missing-extractor reason.**

  Run from `backend/`:

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/models/test_inspection.py -q
  ```

  Expected result: collection or assertion failure because `backend/src/models/inspection.py` does not yet provide the inspection interface.

- [ ] **Step 4: Implement the minimal extractor.**

  Implement these focused helpers:

  ```python
  def inspect_model(path: Path) -> ModelInspection: ...
  def _algorithm_field(model: Any) -> InspectionField: ...
  def _feature_specs_field(model: Any) -> InspectionField: ...
  def _target_classes_field(model: Any) -> InspectionField: ...
  def _image_preprocessing_field(record: ModelRecord) -> InspectionField: ...
  ```

  Use the loaded `ModelRecord` for framework, modality, model type, class values, and existing verified preprocessing inference. For sklearn pipelines, inspect the fitted final estimator rather than reporting generic `Pipeline`. Only derive feature dtypes from explicit fitted transformer evidence; if names or dtypes are not reliable, return `None` or an empty value with `unknown` confidence. Do not use arbitrary docstrings or filename words as descriptions or training notes.

- [ ] **Step 5: Run the extractor tests and verify they pass.**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/models/test_inspection.py -q
  ```

- [ ] **Step 6: Commit the isolated extractor.**

  ```powershell
  git add backend/src/models/inspection.py backend/tests/models/test_inspection.py
  git commit -m "feat: inspect uploaded model metadata"
  ```

---

### Task 2: Expose non-registering model inspection through FastAPI

**Files:**
- Modify: `backend/src/api/schemas.py`
- Modify: `backend/src/api/routes/upload.py`
- Create: `backend/tests/api/test_upload_inspection.py`
- Read: `backend/src/config/settings.py`, `backend/tests/api/test_upload.py`

**Interfaces:**
- Consumes: `UploadFile` and `inspect_model(path)`.
- Produces: `POST /upload/inspect` returning `UploadInspectionResponse` with `model_type`, `framework`, `modality`, and serialized `fields`.

- [ ] **Step 1: Write failing endpoint tests.**

  Add tests for:

  ```python
  response = await client.post(
      "/upload/inspect",
      files={"file": ("iris.pkl", iris_bytes, "application/octet-stream")},
  )
  assert response.status_code == 200
  assert response.json()["fields"]["target_classes"]["value"] == ["0", "1", "2"]
  assert not (tmp_path / "registry.json").exists()
  ```

  Also cover invalid extensions, oversize uploads, loader failures, and temporary-file cleanup. Use a temporary upload directory and assert that inspection does not add a registry record or change the active model.

- [ ] **Step 2: Run the endpoint tests and verify the expected red failure.**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/api/test_upload_inspection.py -q
  ```

- [ ] **Step 3: Add response schemas.**

  Add Pydantic models matching the extractor contract:

  ```python
  class InspectionField(BaseModel):
      value: Any | None = None
      source: str = "unavailable"
      confidence: Literal["high", "medium", "low", "unknown"] = "unknown"

  class UploadInspectionResponse(BaseModel):
      filename: str
      model_type: str
      framework: str
      modality: str
      fields: dict[str, InspectionField]
  ```

- [ ] **Step 4: Implement `POST /upload/inspect`.**

  Reuse the final upload validation rules for extension, sanitized filename, and size. Write the received bytes to a uniquely named temporary file, call `inspect_model`, serialize the result, and remove the temporary file in a `finally` block. Do not call `loader.register()`, `meta_module.store()`, or `save_registry()`.

- [ ] **Step 5: Run the endpoint tests and verify they pass.**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/api/test_upload_inspection.py tests/api/test_upload.py -q
  ```

- [ ] **Step 6: Commit the endpoint.**

  ```powershell
  git add backend/src/api/schemas.py backend/src/api/routes/upload.py backend/tests/api/test_upload_inspection.py
  git commit -m "feat: add model metadata inspection endpoint"
  ```

---

### Task 3: Add the frontend inspection API and merge helper

**Files:**
- Modify: `frontend/src/services/api.js`
- Create: `frontend/src/components/Upload/metadataInspection.js`
- Create: `frontend/tests/components/Upload/metadataInspection.test.js`

**Interfaces:**
- Produces: `inspectModel(file) -> Promise<UploadInspectionResponse>` in the API service.
- Produces: `mergeInspectionSuggestions(currentForm, inspection) -> { values, detectedFields }`.

- [ ] **Step 1: Write failing JavaScript tests for merge behavior.**

  Assert that the helper:

  - fills empty fields from non-empty inspection values;
  - does not overwrite manually edited fields;
  - leaves `null`, empty arrays, and unknown-confidence values empty when no usable value exists;
  - marks populated fields as detected;
  - keeps CSV-provided feature and target values when they are already present.

  Example:

  ```javascript
  const result = mergeInspectionSuggestions(
    { modelName: "manual-name", algorithm: "", targetClasses: "" },
    { fields: {
      model_name: { value: "filename-name", confidence: "high" },
      algorithm: { value: "RandomForestClassifier", confidence: "high" },
      target_classes: { value: ["low", "high"], confidence: "high" },
    }},
    new Set(["modelName"]),
  );
  assert.equal(result.values.modelName, "manual-name");
  assert.equal(result.values.algorithm, "RandomForestClassifier");
  assert.equal(result.detectedFields.has("algorithm"), true);
  ```

- [ ] **Step 2: Run the helper tests and verify they fail before implementation.**

  Run from `frontend/`:

  ```powershell
  npm test -- --test-name-pattern="inspection suggestions"
  ```

- [ ] **Step 3: Implement `inspectModel` and the pure merge helper.**

  `inspectModel` must use `FormData`, append the file under `file`, POST to `/upload/inspect`, parse the JSON error contract consistently with `uploadModel`, and return the response. The merge helper must convert backend arrays into the existing form strings (`target_classes` to comma-separated labels and `feature_specs` to `name:dtype` entries).

- [ ] **Step 4: Run the helper tests and verify they pass.**

  ```powershell
  npm test -- --test-name-pattern="inspection suggestions"
  ```

- [ ] **Step 5: Commit the frontend service/helper.**

  ```powershell
  git add frontend/src/services/api.js frontend/src/components/Upload/metadataInspection.js frontend/tests/components/Upload/metadataInspection.test.js
  git commit -m "feat: add upload metadata inspection client"
  ```

---

### Task 4: Integrate suggestions and indicators into the upload card

**Files:**
- Modify: `frontend/src/components/Upload/MetadataForm.jsx`
- Modify: `frontend/src/App.jsx` only if inspected modality must update the controlled image-mode state
- Modify: `frontend/tests/components/Upload/metadataFormValidation.test.js` or add focused component-source tests alongside the helper tests

**Interfaces:**
- Consumes: `inspectModel`, `mergeInspectionSuggestions`, and the existing CSV import state.
- Produces: editable upload fields with detected-state indicators and existing final metadata payload compatibility.

- [ ] **Step 1: Add failing UI behavior tests.**

  Assert from the rendered/source-level test strategy already used in this repository that `MetadataForm.jsx` calls the inspection client after file selection, renders `Detected` text for suggested values, retains editable inputs, and includes description/training-notes fields.

- [ ] **Step 2: Run the UI tests and verify the expected red failure.**

  ```powershell
  npm test -- --test-name-pattern="Detected|inspection|training notes|description"
  ```

- [ ] **Step 3: Add inspection state and field provenance tracking.**

  Track `inspection`, `inspecting`, `inspectionError`, and a `Set` of manually edited field keys. Request inspection after file selection, but preserve values typed before the response arrives. A field shows `Detected` only when a non-empty suggestion populated an untouched field; manual edits remove that indicator.

- [ ] **Step 4: Add editable description and training-notes inputs.**

  Include both fields in local state and in the existing metadata payload. Keep them blank when inspection has no reliable values.

- [ ] **Step 5: Merge model, algorithm, dataset, features, target classes, and image preprocessing suggestions.**

  Use the helper for string conversion and field-preservation rules. Keep CSV import authoritative for features/targets after it has populated the form. If inspection reports a high-confidence image modality for a `.pkl` eager image model, update image mode only when the user has not manually selected a conflicting mode. Preserve the current `.pt` behavior and image validation.

- [ ] **Step 6: Render compact indicators without disabling inputs.**

  Place a small `Detected` label beside each populated field label. Do not make detected fields read-only. Show inspection errors as non-blocking helper text and leave the normal form usable.

- [ ] **Step 7: Run the focused frontend tests and verify they pass.**

  ```powershell
  npm test -- --test-name-pattern="Detected|inspection|training notes|description|normalization|\.pt uploads"
  ```

- [ ] **Step 8: Commit the upload-card integration.**

  ```powershell
  git add frontend/src/components/Upload/MetadataForm.jsx frontend/src/App.jsx frontend/tests/components/Upload/metadataFormValidation.test.js
  git commit -m "feat: prefill upload metadata from inspected models"
  ```

---

### Task 5: Complete regression verification and project documentation

**Files:**
- Modify: `frontend/AGENTS.md` only if implementation discovers a reusable upload-form or inspection gotcha not already documented
- Modify: `AGENTS.md` only if the inspection endpoint introduces a repository-wide contract that is not already documented

- [ ] **Step 1: Run the backend model and upload regression suite.**

  ```powershell
  Push-Location backend
  .\.venv\Scripts\python.exe -m pytest tests/models tests/api/test_upload.py tests/api/test_models.py -q
  Pop-Location
  ```

- [ ] **Step 2: Run the complete frontend test suite.**

  ```powershell
  Push-Location frontend
  npm test
  Pop-Location
  ```

- [ ] **Step 3: Build the frontend.**

  ```powershell
  Push-Location frontend
  npm run build
  Pop-Location
  ```

- [ ] **Step 4: Run formatting/diff checks.**

  ```powershell
  .\.venv\Scripts\python.exe -m compileall backend/src backend/tests
  git diff --check
  ```

- [ ] **Step 5: Verify the final diff and dirty-work preservation.**

  Confirm the intended inspection files are present, the existing `backend/src/agent/nodes.py` modification remains unstaged/uncommitted unless it was already changed by the user, and no model artifacts, `.env` files, or temporary inspection files were added.

- [ ] **Step 6: Commit documentation-only updates if required.**

  ```powershell
  git add AGENTS.md frontend/AGENTS.md
  git commit -m "docs: record model inspection upload contract"
  ```

## Plan self-review

- Spec coverage: endpoint lifecycle, inference confidence, editable indicators, CSV precedence, image limitations, cleanup, security boundary, and tests are covered by Tasks 1–5.
- Placeholder scan: no `TBD`, `TODO`, or unspecified implementation step is required.
- Type consistency: `InspectionField`, `ModelInspection`, `UploadInspectionResponse`, `inspectModel`, and `mergeInspectionSuggestions` are defined before their consumers.
- Scope: no model-registration redesign, client-side deserialization, or unrelated model/XAI changes are included.
