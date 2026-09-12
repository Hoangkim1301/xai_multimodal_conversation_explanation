# Image-Size-Agnostic Image Classifier Input Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Accept arbitrary uploaded image dimensions and aspect ratios by applying each selected image model's declared preprocessing contract, then disclose the transformation to the user.

**Architecture:** Keep the original attachment in thread-scoped storage. Add a validated per-model image preprocessing contract to metadata, catalog, and registry state. The backend will produce a model-ready tensor plus transform information using aspect-ratio-preserving letterbox padding; prediction and image explanations will consume that same tensor. The agent will receive compact contract metadata, while the tool result and frontend will provide deterministic preprocessing disclosure.

**Tech Stack:** Python 3.10+, Pydantic, FastAPI upload metadata, PIL, NumPy, PyTorch, existing Grad-CAM/occlusion image explainer, React 18, Vite 5, AssistantUI tool cards, pytest, Node test runner, Vite build.

## Global Constraints

- `xai/` and `conv/` MUST NOT import LangGraph/LangChain/FastAPI.
- `agent/` MUST NOT import from `api/`.
- The backend must use the selected model's preprocessing, not the manually active model's preprocessing.
- The original uploaded image must remain unchanged in thread-scoped storage.
- `size` is represented as `[height, width]`.
- The first resize policy is aspect-ratio-preserving `letterbox`; it does not crop or stretch the image.
- The backend must not guess spatial size or normalization when the selected image model has no reliable contract.
- `load_tensor()` must retain its current return type for existing callers.
- Image-facing supported flows remain `get_prediction`, `get_local_explanation`, and `explain_why_not`.
- Image explanation must use the exact preprocessed tensor used by prediction.
- Before implementation changes touching LangGraph, LangChain, FastAPI, or AssistantUI, fetch the current official documentation listed in the repository `AGENTS.md` files.
- Run focused tests after each task, then the full backend suite, frontend build, and `git diff --check` before claiming completion.
- Never commit `.env`, API tokens, model artifacts, or generated uploads.
- Preserve unrelated working-tree changes; never use `git add .`.

## File Map

### Model contract and catalog

- Modify: `backend/src/models/metadata.py` — add the validated image preprocessing schema to `ModelMetadata`.
- Modify: `backend/src/models/loader.py` — normalize contract storage, infer only reliable channel hints, and preserve registry compatibility.
- Modify: `backend/src/models/catalog.py` — expose display-safe image preprocessing fields to the agent and model summaries.
- Modify: `backend/src/config/prompts.py` — instruct the agent to use catalog input contracts and disclose applied transformations.
- Modify: `backend/src/api/routes/upload.py` — validate and persist image metadata through the existing upload flow.
- Modify: `backend/src/api/schemas.py` — expose the contract in model-list responses for the frontend.
- Create: `backend/tests/models/test_metadata.py` — validate image preprocessing metadata.
- Modify: `backend/tests/models/test_loader.py`, `backend/tests/models/test_catalog.py`.

### Image preprocessing and explanations

- Modify: `backend/src/models/instance_store.py` — add letterbox loading and transform information while retaining `load_tensor()`.
- Modify: `backend/src/xai/image.py` — add original-coordinate heatmap projection and optional original-image overlay rendering without changing the existing direct-call contract.
- Create: `backend/tests/models/test_image_preprocessing.py` — pure loader and transform tests.
- Modify: `backend/tests/xai/test_image.py` — projection and visualization regression tests.

### Tool and UI integration

- Modify: `backend/src/agent/tools/prediction/tool.py` — attach preprocessing details to image prediction results.
- Modify: `backend/src/agent/tools/local_expl/tool.py` — use the richer image loader and attach preprocessing details.
- Modify: `backend/src/agent/tools/why_not/tool.py` — use the richer image loader and attach preprocessing details.
- Modify: `frontend/src/App.jsx` — expose image-model metadata mode independent of `.pt` extension.
- Modify: `frontend/src/components/Upload/MetadataForm.jsx` — collect and serialize the image preprocessing contract.
- Modify: `frontend/src/components/Explanation/PredictionCard.jsx`, `frontend/src/components/Explanation/LocalExplanation.jsx`, `frontend/src/components/Explanation/WhyNotExplanation.jsx` — render disclosure consistently.
- Create: `frontend/src/components/Explanation/PreprocessingNotice.jsx` — render the common deterministic notice.
- Create: `frontend/src/utils/preprocessingNotice.js` — format the common disclosure text.
- Create: `frontend/src/utils/preprocessingNotice.test.js` — test disclosure formatting without a browser.

## Implementation Tasks

### Task 1: Add the validated per-model image preprocessing contract

**Files:**
- Modify: `backend/src/models/metadata.py`
- Modify: `backend/src/models/loader.py`
- Modify: `backend/src/models/catalog.py`
- Modify: `backend/src/config/prompts.py`
- Modify: `backend/src/api/schemas.py`
- Test: `backend/tests/models/test_metadata.py`
- Test: `backend/tests/models/test_loader.py`
- Test: `backend/tests/models/test_catalog.py`

**Interfaces:**
- Produce `ImagePreprocessingMetadata` with fields `size: tuple[int, int]`, `color_mode: Literal["rgb", "grayscale"]`, `resize_mode: Literal["letterbox"]`, `pad_value: float`, `normalize_mean: list[float]`, and `normalize_std: list[float]`.
- Add `ModelMetadata.image_preprocessing: ImagePreprocessingMetadata | None`.
- Continue storing `ModelRecord.preprocessing` as a JSON-compatible dictionary for `registry.json` and `instance_store.load_tensor()`.
- Add a display-safe `image_preprocessing` object to `ModelCatalogEntry.to_dict()` only for image models.

- [ ] **Step 1: Write failing schema tests.**

```python
def test_image_preprocessing_accepts_rgb_contract():
    metadata = ModelMetadata.model_validate({
        "name": "CIFAR image model",
        "dataset": {"name": "CIFAR-10", "target_classes": ["cat", "dog"]},
        "image_preprocessing": {
            "size": [32, 32],
            "color_mode": "rgb",
            "resize_mode": "letterbox",
            "pad_value": 0.0,
            "normalize_mean": [0.5, 0.5, 0.5],
            "normalize_std": [0.5, 0.5, 0.5],
        },
    })

    assert metadata.image_preprocessing.size == (32, 32)
    assert metadata.image_preprocessing.color_mode == "rgb"


def test_image_preprocessing_rejects_channel_statistic_mismatch():
    with pytest.raises(ValidationError):
        ModelMetadata.model_validate({
            "name": "Invalid image model",
            "dataset": {"name": "images"},
            "image_preprocessing": {
                "size": [224, 224],
                "color_mode": "rgb",
                "resize_mode": "letterbox",
                "normalize_mean": [0.5],
                "normalize_std": [0.5],
            },
        })
```

- [ ] **Step 2: Run the schema tests and verify the new contract fails before implementation.**

Run from `backend/`:

```powershell
python -m pytest tests/models/test_metadata.py -q
```

Expected: the new tests fail because the image preprocessing model and field do not exist.

- [ ] **Step 3: Implement the Pydantic contract.**

Use explicit validation rules:

```python
class ImagePreprocessingMetadata(BaseModel):
    size: tuple[int, int]
    color_mode: Literal["rgb", "grayscale"] = "rgb"
    resize_mode: Literal["letterbox"] = "letterbox"
    pad_value: float = Field(default=0.0, ge=0.0, le=1.0)
    normalize_mean: list[float] = Field(default_factory=list)
    normalize_std: list[float] = Field(default_factory=list)
```

Validate positive dimensions, a configured maximum target pixel count, and normalization lengths of zero or one value for grayscale and exactly three values for RGB. Use the same validation path for upload JSON and restored registry data.

- [ ] **Step 4: Add model-record/catalog/prompt plumbing.**

When upload metadata contains `image_preprocessing`, serialize it into `record.preprocessing`. Keep existing `_infer_preprocessing()` behavior for reliable known bundles, but do not infer a spatial size or normalization from a generic CNN. Add catalog text such as `input_size=32x32; color_mode=rgb; resize=letterbox` so the agent can distinguish models with different contracts. Add prompt rules that tell the agent to mention `preprocessing_applied` after image tool calls and to say when no transformation was needed.

- [ ] **Step 5: Run the focused model tests.**

Run from `backend/`:

```powershell
python -m pytest tests/models/test_metadata.py tests/models/test_loader.py tests/models/test_catalog.py -q
```

Expected: all focused tests pass, including old registry round-trip tests.

- [ ] **Step 6: Commit the contract changes.**

```powershell
git add backend/src/models/metadata.py backend/src/models/loader.py backend/src/models/catalog.py backend/src/config/prompts.py backend/src/api/schemas.py backend/tests/models/test_metadata.py backend/tests/models/test_loader.py backend/tests/models/test_catalog.py
git commit -m "feat: add image preprocessing model contracts"
```

### Task 2: Implement aspect-ratio-preserving image preprocessing

**Files:**
- Modify: `backend/src/models/instance_store.py`
- Create: `backend/tests/models/test_image_preprocessing.py`
- Modify: `backend/tests/api/test_instance.py`

**Interfaces:**
- Produce `ImageTransformInfo` with `to_dict() -> dict[str, Any]` and fields for original size, resized content size, model input size, scale, padding, color mode, resize mode, and whether a transformation occurred.
- Produce `load_tensor_with_info(instance_id: str, preprocessing: dict | None = None) -> tuple[Any, ImageTransformInfo] | None`.
- Preserve `load_tensor(instance_id: str, preprocessing: dict | None = None) -> Any | None` by delegating to `load_tensor_with_info()` and returning only the tensor.

- [ ] **Step 1: Write failing letterbox tests.**

```python
def test_landscape_image_is_resized_and_padded_to_32x32(tmp_path, monkeypatch):
    instance_id = _store_image(tmp_path, width=640, height=480)

    tensor, info = instance_store.load_tensor_with_info(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
    assert info.original_size == {"width": 640, "height": 480}
    assert info.resized_content_size == {"width": 32, "height": 24}
    assert info.padding == {"left": 0, "top": 4, "right": 0, "bottom": 4}
    assert info.transformed is True


def test_load_tensor_keeps_legacy_tensor_only_return_type(tmp_path):
    instance_id = _store_image(tmp_path, width=32, height=32)
    tensor = instance_store.load_tensor(
        instance_id,
        {"size": [32, 32], "color_mode": "rgb", "resize_mode": "letterbox"},
    )

    assert tuple(tensor.shape) == (1, 3, 32, 32)
```

- [ ] **Step 2: Run the new preprocessing tests and verify failure.**

Run from `backend/`:

```powershell
python -m pytest tests/models/test_image_preprocessing.py -q
```

Expected: FAIL because `load_tensor_with_info()` and transform metadata do not exist.

- [ ] **Step 3: Implement letterbox loading.**

Decode through PIL, convert to the configured color mode, calculate:

```python
scale = min(target_width / original_width, target_height / original_height)
content_width = max(1, round(original_width * scale))
content_height = max(1, round(original_height * scale))
left = (target_width - content_width) // 2
top = (target_height - content_height) // 2
```

Resize with a high-quality deterministic interpolation, paste onto a target-sized canvas using `pad_value`, convert to channel-first float32 data in `[0, 1]`, and apply channel-matched normalization. Reject missing target size, unsupported resize modes, invalid channels, and oversized decoded images with stable errors at the tool/API boundary.

- [ ] **Step 4: Preserve old behavior for explicit legacy callers.**

Keep `load_tensor()` returning `None` for missing/non-image records and a 4D tensor for valid records. Existing callers that pass no size continue to receive the existing color conversion and original dimensions only for records explicitly allowed to use legacy behavior; new image-model upload validation must require a contract before model execution.

- [ ] **Step 5: Add edge-case tests and run them.**

Cover portrait, square, one-pixel-wide, already-target-sized, grayscale, RGB, normalization, pad placement, invalid dimensions, and maximum pixel-count enforcement. Run:

```powershell
python -m pytest tests/models/test_image_preprocessing.py tests/api/test_instance.py -q
```

Expected: all new and existing instance tests pass.

- [ ] **Step 6: Commit the preprocessing implementation.**

```powershell
git add backend/src/models/instance_store.py backend/tests/models/test_image_preprocessing.py backend/tests/api/test_instance.py
git commit -m "feat: normalize arbitrary image sizes for models"
```

### Task 3: Integrate preprocessing details into image tools

**Files:**
- Modify: `backend/src/agent/tools/prediction/tool.py`
- Modify: `backend/src/agent/tools/local_expl/tool.py`
- Modify: `backend/src/agent/tools/why_not/tool.py`
- Modify: `backend/tests/api/test_instance.py`
- Modify: `backend/tests/agent/tools/test_prediction.py`, `backend/tests/agent/tools/test_local_expl.py`, and `backend/tests/agent/tools/test_why_not.py`

**Interfaces:**
- Each image tool adds `preprocessing_applied: dict[str, Any]` to successful image results.
- The payload is produced from `ImageTransformInfo.to_dict()` and never contains file paths, credentials, prompts, or model internals.
- Each image tool continues to require the active thread attachment and selected `model_id` behavior already enforced by the graph.

- [ ] **Step 1: Write failing tool tests.**

Create a non-32x32 test image and assert that `get_prediction.invoke()` returns:

```python
assert result["preprocessing_applied"] == {
    "original_size": {"width": 80, "height": 40},
    "model_input_size": {"width": 32, "height": 32},
    "resize_applied": True,
    "resize_mode": "letterbox",
    "resized_content_size": {"width": 32, "height": 16},
    "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
    "color_mode": "rgb",
    "normalization_applied": False,
}
```

Add equivalent assertions for local explanation and why-not, plus a no-op case for an already 32x32 image.

- [ ] **Step 2: Run the focused tool tests and verify failure.**

Run from `backend/`:

```powershell
python -m pytest tests/agent/tools -q -k "image or prediction or local or why_not"
```

Expected: FAIL because image tools currently return no common preprocessing payload.

- [ ] **Step 3: Update all three tools to use `load_tensor_with_info()`.**

For each image branch, load the tensor using `record.preprocessing`, retain the existing missing-attachment error, call the model/explainer with that tensor, and merge the same `preprocessing_applied` payload into the successful result. Do not call `loader.get_active()` inside a tool; continue resolving the selected `model_id` through `resolve_model()`.

- [ ] **Step 4: Verify tool consistency and attachment behavior.**

Run:

```powershell
python -m pytest tests/agent/tools tests/api/test_instance.py -q
```

Expected: prediction, local explanation, why-not, replacement, missing-image, and thread-scoped attachment tests pass.

- [ ] **Step 5: Commit tool integration.**

```powershell
git add backend/src/agent/tools/prediction/tool.py backend/src/agent/tools/local_expl/tool.py backend/src/agent/tools/why_not/tool.py backend/tests/agent/tools backend/tests/api/test_instance.py
git commit -m "feat: disclose image preprocessing in tool results"
```

### Task 4: Map image explanations back to the original image

**Files:**
- Modify: `backend/src/xai/image.py`
- Modify: `backend/src/agent/tools/local_expl/tool.py`
- Modify: `backend/src/agent/tools/why_not/tool.py`
- Modify: `backend/tests/xai/test_image.py`

**Interfaces:**
- Add `project_heatmap_to_original(heatmap: np.ndarray, transform_info: dict[str, Any]) -> np.ndarray` as a pure image utility.
- Extend `ImageExplainer.explain()` with optional `original_image: Any | None = None` and `transform_info: dict[str, Any] | None = None` arguments; existing calls remain valid.
- Preserve existing `heatmap_b64` and `overlay_b64` fields for callers that do not provide original-image context.
- Add `original_overlay_b64` and `visualization_space` only when original-image projection is available.

- [ ] **Step 1: Write failing projection tests.**

```python
def test_project_heatmap_removes_padding_and_restores_original_size():
    heatmap = np.ones((32, 32), dtype=np.float32)
    projected = project_heatmap_to_original(
        heatmap,
        {
            "original_size": {"width": 80, "height": 40},
            "model_input_size": {"width": 32, "height": 32},
            "resized_content_size": {"width": 32, "height": 16},
            "padding": {"left": 0, "top": 8, "right": 0, "bottom": 8},
        },
    )

    assert projected.shape == (40, 80)
    assert np.allclose(projected, 1.0)
```

- [ ] **Step 2: Run the projection tests and verify failure.**

Run from `backend/`:

```powershell
python -m pytest tests/xai/test_image.py -q -k "project or overlay"
```

Expected: FAIL because projection and original overlays do not exist.

- [ ] **Step 3: Implement projection and optional original overlay.**

Crop the model-space heatmap using the recorded padding, resize the content heatmap to the original width and height, renormalize only for display, and blend it with the original RGB image when provided. Never treat padded pixels as original content. Keep direct `ImageExplainer.explain()` tests and TorchScript occlusion behavior unchanged.

- [ ] **Step 4: Pass original-image context from image tools.**

Add a read-only `load_image()` helper in `instance_store.py` or use the stored instance path through a dedicated safe API. The tools pass the original RGB image and transform info to `ImageExplainer.explain()`. Keep the model tensor and original display image separate so normalization never contaminates display output.

- [ ] **Step 5: Run the full image test set.**

Run from `backend/`:

```powershell
python -m pytest tests/xai/test_image.py tests/agent/tools -q
```

Expected: all existing Grad-CAM, TorchScript occlusion, LIME, and new coordinate tests pass.

- [ ] **Step 6: Commit explanation projection.**

```powershell
git add backend/src/xai/image.py backend/src/models/instance_store.py backend/src/agent/tools/local_expl/tool.py backend/src/agent/tools/why_not/tool.py backend/tests/xai/test_image.py backend/tests/agent/tools
git commit -m "feat: project image explanations to original coordinates"
```

### Task 5: Add upload metadata and deterministic frontend disclosure

**Files:**
- Modify: `frontend/src/App.jsx`
- Modify: `frontend/src/components/Upload/MetadataForm.jsx`
- Create: `frontend/src/components/Explanation/PreprocessingNotice.jsx`
- Modify: `frontend/src/components/Explanation/PredictionCard.jsx`
- Modify: `frontend/src/components/Explanation/LocalExplanation.jsx`
- Modify: `frontend/src/components/Explanation/WhyNotExplanation.jsx`
- Create: `frontend/src/utils/preprocessingNotice.js`
- Create: `frontend/src/utils/preprocessingNotice.test.js`

**Interfaces:**
- `PreprocessingNotice` accepts `preprocessingApplied` and renders original size, model input size, resize mode, padding, color conversion, and normalization status.
- The notice renders a no-op message when the original image already matches the model input contract.
- The upload form serializes `image_preprocessing` with `[height, width]` order and does not send tabular feature specs or CSV data for image mode.

- [ ] **Step 1: Write a focused test for disclosure formatting.**

Test that this payload:

```javascript
const preprocessingApplied = {
  original_size: { width: 640, height: 480 },
  model_input_size: { width: 32, height: 32 },
  resize_applied: true,
  resize_mode: "letterbox",
  resized_content_size: { width: 32, height: 24 },
  padding: { left: 0, top: 4, right: 0, bottom: 4 },
  color_mode: "rgb",
  normalization_applied: true,
};
```

renders text containing `640×480`, `32×32`, `letterbox`, and `padding`, without saying `cropped`.

- [ ] **Step 2: Implement the upload form fields and modality selection.**

Use an explicit image-classifier mode in the app/form so eager `.pkl` image classifiers receive image metadata fields as well as `.pt` models. Collect target height, target width, color mode, pad value, mean, and standard deviation. Validate required values client-side, but keep backend validation authoritative. Continue supporting the existing `.pkl` and `.pt` file picker and drag/drop checks.

- [ ] **Step 3: Implement the reusable notice.**

Normalize tool results before reading fields, guard the initial `result === undefined` loading state, and use the existing card-specific schemas. Render the notice alongside the prediction/explanation visual, preferring `original_overlay_b64` when available and labeling model-space visuals otherwise.

- [ ] **Step 4: Add the notice to all supported image cards.**

Use `preprocessing_applied` from prediction, local explanation, and why-not results. Do not duplicate formatting logic in each card. Keep existing serialized-result normalization behavior intact.

- [ ] **Step 5: Build the frontend.**

Run from `frontend/`:

```powershell
npm run build
```

Expected: build succeeds; any existing bundle-size warning is reported but does not block this feature.

- [ ] **Step 6: Commit the frontend changes.**

```powershell
git add frontend/src/App.jsx frontend/src/components/Upload/MetadataForm.jsx frontend/src/components/Explanation/PreprocessingNotice.jsx frontend/src/components/Explanation/PredictionCard.jsx frontend/src/components/Explanation/LocalExplanation.jsx frontend/src/components/Explanation/WhyNotExplanation.jsx
git commit -m "feat: show image preprocessing details in the UI"
```

### Task 6: Add end-to-end regression coverage and documentation

**Files:**
- Modify: `backend/tests/api/test_upload.py`
- Modify: `backend/tests/api/test_instance.py`
- Modify: `backend/tests/agent/test_model_routing_single_llm.py`.
- Create: `evaluation/scenarios/cases/standard-image-preprocessing-033.yaml` — observe arbitrary-size preprocessing and disclosure through the normal black-box runner.
- Modify: `evaluation/scenarios/suites/smoke.yaml` — include the new preprocessing scenario.
- Modify: `README.md` and the relevant `AGENTS.md` section with the finalized metadata contract.

**Interfaces:**
- The live black-box observer continues to use thread attachments and exact model catalog names.
- Evaluation observations may assert `preprocessing_applied.model_input_size` and `resize_mode` without exposing internal file paths.

- [ ] **Step 1: Add upload/restore regression coverage.**

Upload an image model with `[32, 32]` metadata, verify the returned model summary/catalog includes `32x32`, save and restore the registry, and verify the same preprocessing contract remains available after restore. Register a second image model with `[224, 224]` metadata and confirm selected-model routing uses the selected contract.

- [ ] **Step 2: Add arbitrary-size black-box cases.**

Exercise `evaluation/fixtures/images/landscape-80x40.png`, `evaluation/fixtures/images/portrait-40x80.png`, `evaluation/fixtures/images/dark-square.png`, and an already-target-sized 32x32 attachment through prediction and local explanation. Create the two non-square fixtures as deterministic PNGs in the evaluation fixture directory and verify the response contains the selected model label plus preprocessing disclosure. Verify missing metadata returns configuration error before model invocation.

- [ ] **Step 3: Audit attachment lifecycle regressions.**

Run image replacement, missing-image clarification, and parallel thread-isolation cases. Confirm the new transform metadata does not reintroduce global/latest-image fallback or cross-thread attachment use.

- [ ] **Step 4: Run repository verification.**

From `backend/`:

```powershell
python -m pytest -q
```

From the repository root:

```powershell
python -m pytest evaluation/tests -q
```

From `frontend/`:

```powershell
npm run build
```

Then run:

```powershell
git diff --check
git status --short
```

Expected: focused and full tests pass, frontend build succeeds, and only intended feature files are changed; unrelated user files remain untouched.

- [ ] **Step 5: Perform live browser verification.**

With the normal frontend, FastAPI, and LangGraph services running, upload/select an image model with a 32x32 contract. Attach a non-32x32 image and ask for prediction, local explanation, and why-not. Confirm the assistant and UI disclose the transformation, the visual is correctly labeled, and a replacement attachment uses the new image.

- [ ] **Step 6: Commit documentation and verification updates.**

```powershell
git add backend/tests/api/test_upload.py backend/tests/api/test_instance.py backend/tests/agent/test_model_routing_single_llm.py evaluation/scenarios/cases/standard-image-preprocessing-033.yaml evaluation/scenarios/suites/smoke.yaml evaluation/fixtures/images/landscape-80x40.png evaluation/fixtures/images/portrait-40x80.png README.md AGENTS.md backend/AGENTS.md frontend/AGENTS.md
git commit -m "test: verify image preprocessing across modalities"
```

## Handoff

Plan complete and saved to `docs/superpowers/plans/2026-09-09-image-size-normalization.md`. Execute it with either the subagent-driven-development workflow, which creates a fresh review boundary per task, or the executing-plans workflow, which batches tasks with checkpoints. Create an isolated worktree at execution time if the implementation should not touch the current checkout.
