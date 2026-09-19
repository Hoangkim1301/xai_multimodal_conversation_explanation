# Image Model Completeness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make a reproducible Kaggle-backed image model and make image training data usable by global explanation and performance tools, then verify the complete supported picture-model workflow.

**Architecture:** Add a framework-independent image training-data adapter under `backend/src/xai/` that parses labeled flattened-image CSVs into normalized `[N,C,H,W]` tensors and labels. The global-explanation and performance tools will use that adapter only for image records; tabular and text paths remain unchanged. A repeatable training script will download/read the Kaggle MNIST CSV, train an eager PyTorch CNN, and produce local test fixtures and metadata for explicit registration.

**Tech Stack:** Python 3.10+, pandas, NumPy, PyTorch, scikit-learn metrics, FastAPI upload route, existing SIMXAI tool registry and black-box evaluation harness.

## Global Constraints

- Keep `xai/` free of LangGraph, LangChain, and FastAPI imports.
- Keep image preprocessing explicit: 28x28 grayscale, pixel values scaled to `[0,1]`, then MNIST mean/std normalization.
- Preserve the existing image model behavior and the intentional unsupported status of image counterfactual and stability tools.
- Do not modify or delete user model/data files through the evaluation harness.
- Do not commit `.env`, credentials, or generated model/data binaries.
- Run backend tests from `backend/` so `src` resolves correctly.
- Use `python -m pytest evaluation/tests -q` from the repository root for evaluator tests.

## Files and responsibilities

- Create `backend/src/xai/image_training.py`: parse and validate image training CSVs; return normalized tensors and labels; compute image predictions/probabilities.
- Create `backend/tests/xai/test_image_training.py`: real parser/validation tests using temporary CSV fixtures and a small eager CNN.
- Modify `backend/src/agent/tools/global_expl/tool.py`: pass image adapter tensors to `ImageExplainer.global_explain`.
- Modify `backend/src/agent/tools/performance/tool.py`: evaluate image tensors with the callable PyTorch model and reuse metric formatting without invoking `.predict`.
- Modify `backend/src/xai/performance.py`: expose a prediction-based metric helper while preserving the existing sklearn-model API.
- Modify `backend/src/xai/image.py`: aggregate Grad-CAM for eager models and fall back to occlusion aggregation for TorchScript models.
- Modify `backend/tests/agent/tools/test_global_expl.py` and create/modify performance tests: prove image training data is converted before dispatch and image metrics work.
- Create `uploads_temp/mnist_kaggle/train_mnist_image_model.py`: download/read the Kaggle MNIST CSV, train the eager CNN, save a local TorchScript model and deterministic digit fixtures, and print measured test accuracy.
- Create `uploads_temp/mnist_kaggle/README.md`: record the Kaggle source, license, artifact names, preprocessing contract, and exact reproduction command.
- Keep generated `mnist_kaggle_eager_cnn.pt`, canonical training CSV, and fixture PNGs under `uploads_temp/mnist_kaggle/`; they are runtime artifacts, not committed source.

### Task 1: Add the image training-data adapter

**Files:**
- Create: `backend/src/xai/image_training.py`
- Test: `backend/tests/xai/test_image_training.py`

**Interfaces:**
- `load_image_training_data(path: Path, preprocessing: dict, classes: list[str] | None = None) -> ImageTrainingData`
- `ImageTrainingData.inputs`: a `torch.Tensor` with shape `[N,C,H,W]` and dtype `float32`.
- `ImageTrainingData.labels`: a one-dimensional NumPy array of integer class indices.
- `ImageTrainingData.features`: a two-dimensional NumPy array containing the unnormalized flattened pixel values for diagnostics/performance reporting.
- `ImageTrainingData.sample_count`: the validated row count.

- [ ] **Step 1: Write the failing parser tests**

```python
def test_load_image_training_data_reshapes_and_normalizes_mnist_csv(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "mnist.csv", rows=2)

    data = load_image_training_data(
        csv_path,
        {
            "size": [28, 28],
            "color_mode": "grayscale",
            "normalize_mean": [0.1307],
            "normalize_std": [0.3081],
        },
        classes=[str(i) for i in range(10)],
    )

    assert tuple(data.inputs.shape) == (2, 1, 28, 28)
    assert data.inputs.dtype == torch.float32
    assert data.labels.tolist() == [1, 9]
    assert data.sample_count == 2
    assert data.features.shape == (2, 784)
    assert data.inputs[0, 0, 0, 0].item() == pytest.approx(
        (1.0 - 0.1307) / 0.3081
    )


def test_load_image_training_data_rejects_wrong_pixel_count(tmp_path):
    csv_path = write_csv_with_pixel_count(tmp_path / "bad.csv", pixel_count=10)

    with pytest.raises(ValueError, match="784 pixel values"):
        load_image_training_data(
            csv_path,
            {"size": [28, 28], "color_mode": "grayscale"},
        )


def test_load_image_training_data_accepts_label_first_kaggle_layout(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "kaggle.csv", rows=1, label_first=True)

    data = load_image_training_data(
        csv_path,
        {"size": [28, 28], "color_mode": "grayscale"},
    )

    assert data.labels.tolist() == [1]
    assert tuple(data.inputs.shape) == (1, 1, 28, 28)
```

- [ ] **Step 2: Run the focused tests and verify the expected failure**

Run from `backend/`:

```powershell
python -m pytest tests/xai/test_image_training.py -q
```

Expected: collection or assertion failure because `image_training` and `load_image_training_data` do not yet exist.

- [ ] **Step 3: Implement the minimal adapter**

Implement `ImageTrainingData` as a dataclass. Read the CSV with pandas, identify a label column named `label`, `target`, or `class` when present, otherwise use the final column, and require exactly `height * width * channels` numeric pixel columns. Convert pixels from 0-255 to `[0,1]`, reshape to NCHW, apply per-channel normalization from `preprocessing`, validate integer labels against `classes` when supplied, and raise `ValueError` with the offending contract detail for malformed data.

- [ ] **Step 4: Run the focused tests and verify they pass**

```powershell
python -m pytest tests/test_mnist_training_script.py -q
```

Expected: all adapter tests pass.

- [ ] **Step 5: Commit the adapter**

```powershell
git add backend/src/xai/image_training.py backend/tests/xai/test_image_training.py
git commit -m "feat: add image training data adapter"
```

### Task 2: Integrate global explanation and performance

**Files:**
- Modify: `backend/src/agent/tools/global_expl/tool.py:30-49`
- Modify: `backend/src/agent/tools/performance/tool.py`
- Modify: `backend/src/xai/performance.py`
- Test: `backend/tests/agent/tools/test_global_expl.py`
- Test: `backend/tests/agent/tools/test_performance_tool.py`

**Interfaces:**
- `compute_performance_from_predictions(y_true, y_pred, y_proba=None, metric="all") -> dict` preserves the existing metric keys and sample count.
- The image global tool calls `load_image_training_data(...)` and passes `data.inputs` as an iterable of single-sample tensors.
- The image performance tool calls the image model on `data.inputs` under `torch.no_grad()` and passes labels/predictions/probabilities to the prediction-based metric helper.

- [ ] **Step 1: Write failing integration tests**

```python
def test_image_global_explanation_receives_4d_training_tensors(image_record, image_csv, monkeypatch):
    loader.set_training_data(image_record.model_id, image_csv)
    calls = []

    class RecordingImageExplainer:
        def global_explain(self, model, data, **kwargs):
            batches = list(data)
            calls.append(batches)
            return {"method": "gradcam_global", "sample_count": len(batches)}

    monkeypatch.setattr("src.agent.tools.global_expl.tool.ImageExplainer", RecordingImageExplainer)
    result = get_global_explanation.invoke({"model_id": image_record.model_id})

    assert "error" not in result
    assert calls[0][0].shape == (1, 1, 28, 28)


def test_image_performance_evaluates_callable_model(image_record, image_csv):
    loader.set_training_data(image_record.model_id, image_csv)
    result = get_model_performance.invoke({
        "model_id": image_record.model_id,
        "metric": "accuracy",
    })

    assert "error" not in result
    assert result["accuracy"] == pytest.approx(1.0)
    assert result["n_samples"] == 2
```

- [ ] **Step 2: Run the focused integration tests and verify they fail for the old contract**

```powershell
python -m pytest tests/agent/tools/test_global_expl.py tests/agent/tools/test_performance_tool.py -q
```

Expected: the global test observes invalid flattened rows and the performance test fails because the PyTorch model has no `.predict` method.

- [ ] **Step 3: Implement modality-specific dispatch and prediction-based metrics**

Keep the current missing-data responses. In the image branch, load the adapter using the model record's preprocessing/classes and pass `data.inputs[i:i + 1]` to global explanation. In `ImageExplainer.global_explain`, use Grad-CAM when module hooks are available and use the existing single-image occlusion computation as the fallback for TorchScript models, returning `occlusion_global` when fallback data is used. In performance, load the adapter, run the callable model, derive class indices with `argmax`, derive probabilities from logits with softmax when available, and call `compute_performance_from_predictions`. Keep the existing tabular/text branches unchanged and preserve the public output keys.

- [ ] **Step 4: Run backend regression tests**

```powershell
python -m pytest tests/xai/test_image_training.py tests/agent/tools/test_global_expl.py tests/agent/tools/test_performance_tool.py -q
python -m pytest tests/xai tests/agent/tools -q
```

Expected: focused tests and the existing image/tool suites pass.

- [ ] **Step 5: Commit the integration**

```powershell
git add backend/src/xai/performance.py backend/src/agent/tools/global_expl/tool.py backend/src/agent/tools/performance/tool.py backend/tests/agent/tools/test_global_expl.py backend/tests/agent/tools/test_performance_tool.py
git commit -m "feat: enable image training data explanations and metrics"
```

### Task 3: Build the Kaggle-backed image model artifact

**Files:**
- Create: `uploads_temp/mnist_kaggle/train_mnist_image_model.py`
- Create: `uploads_temp/mnist_kaggle/README.md`
- Generate locally (untracked): `uploads_temp/mnist_kaggle/mnist_train_canonical.csv`
- Generate locally (untracked): `uploads_temp/mnist_kaggle/mnist_kaggle_eager_cnn.pt`
- Generate locally (untracked): `uploads_temp/mnist_kaggle/mnist_digit_1.png`, `mnist_digit_9.png`

**Interfaces:**
- `read_kaggle_mnist(csv_path, limit_per_class=None) -> tuple[torch.Tensor, torch.Tensor]` returns normalized NCHW tensors and integer labels.
- `build_model() -> torch.nn.Module` returns an eager CNN with a final ten-class output.
- The script accepts `--archive`, `--output-dir`, `--train-per-class`, and `--test-per-class` arguments and prints source, sample counts, accuracy, and artifact paths.

- [ ] **Step 1: Add a parser regression test for the training script**

```python
def test_kaggle_reader_returns_model_ready_tensors(tmp_path):
    csv_path = write_mnist_csv(tmp_path / "mnist_train.csv", rows=20)
    images, labels = read_kaggle_mnist(csv_path, limit_per_class=2)

    assert images.ndim == 4
    assert images.shape[1:] == (1, 28, 28)
    assert images.dtype == torch.float32
    assert len(images) == len(labels)
```

- [ ] **Step 2: Run the test to verify the training reader is missing**

```powershell
python -m pytest tests/test_mnist_training_script.py -q
```

Expected: the `read_kaggle_mnist` regression test fails until the script is present/importable.

- [ ] **Step 3: Implement and run the reproducible training script**

Download the public Kaggle archive without credentials using the public dataset endpoint, extract the CSV, read a balanced deterministic subset, train for a fixed number of epochs with a fixed seed, save a TorchScript model, and emit two correctly labeled PNG fixtures. Write the canonical CSV with pixels first and `label` last so the generic upload metadata remains unambiguous, while the adapter also supports the original label-first Kaggle layout.

Run:

```powershell
python uploads_temp/mnist_kaggle/train_mnist_image_model.py --output-dir uploads_temp/mnist_kaggle --train-per-class 500 --test-per-class 100
```

Expected: a measured test accuracy, model path, canonical CSV path, and two fixture paths.

- [ ] **Step 4: Validate the generated artifact before registration**

```powershell
python -c "import torch; m=torch.jit.load('uploads_temp/mnist_kaggle/mnist_kaggle_eager_cnn.pt', map_location='cpu'); print(type(m).__name__)"
```

Then run the model against both generated fixtures and confirm outputs are valid labels `0`-`9`.

- [ ] **Step 5: Commit only the reproducible source and documentation**

```powershell
git add uploads_temp/mnist_kaggle/train_mnist_image_model.py uploads_temp/mnist_kaggle/README.md
git commit -m "feat: add reproducible Kaggle MNIST image model build"
```

Do not stage the downloaded archive, generated model, canonical CSV, or PNG artifacts.

### Task 4: Register and exercise the complete picture-model workflow

**Files:**
- Modify runtime state only: local `uploads/registry.json` and `uploads/` training-data/model paths through the normal upload/registration flow.
- Generate report artifacts in the evaluator-generated run directories below `evaluation/results/runs/`.

- [ ] **Step 1: Register the new model with explicit metadata**

Use the normal model upload/registration path with:

```json
{
  "modality": "image",
  "classes": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
  "image_preprocessing": {
    "size": [28, 28],
    "color_mode": "grayscale",
    "resize_mode": "letterbox",
    "pad_value": 0.0,
    "normalize_mean": [0.1307],
    "normalize_std": [0.3081]
  }
}
```

Associate the canonical CSV through `POST /upload/training-data` and verify `/models` reports a non-null `training_data_path`.

- [ ] **Step 2: Run the direct supported-tool matrix**

For the new model and both generated digit instances, call:

```text
get_prediction
get_local_explanation
explain_why_not
get_global_explanation
get_model_performance(metric="accuracy")
get_data_information
get_model_information
get_output_information
```

Require no error, valid labels, preprocessing metadata on image-local outputs, heatmap/overlay payloads for local explanations, positive global sample count, and a numeric accuracy. Call `explain_how_to_be_that` and `explain_how_to_still_be_this` separately and require their documented image-unsupported errors.

- [ ] **Step 3: Recheck the existing MNIST and CIFAR supported tools**

Repeat prediction, local explanation, and why-not against the existing models and confirm no regression. Do not count out-of-distribution dog/cat predictions as accuracy evidence.

- [ ] **Step 4: Run the black-box image scenarios**

Start/verify the normal services and run the complete smoke and extreme suites. Extract all eight image-related scenario IDs from the YAML corpus, classify each image call as passed/failed, and distinguish image tool failures from broader routing/clarification failures.

```powershell
python -m pytest evaluation/tests -q
.\.venv\Scripts\simxai-eval.exe validate --suite smoke
.\.venv\Scripts\simxai-eval.exe validate --suite extreme
.\.venv\Scripts\simxai-eval.exe run --suite smoke --profile live_server --langgraph-url http://127.0.0.1:8123 --api-url http://127.0.0.1:8001
.\.venv\Scripts\simxai-eval.exe run --suite extreme --profile live_server --langgraph-url http://127.0.0.1:8123 --api-url http://127.0.0.1:8001
```

Capture each printed `Created evaluation run: ...` identifier and use that exact identifier for the corresponding `score` and `report` commands.

- [ ] **Step 5: Validate artifacts and report evidence**

Run the canonical artifact validator and record exact run IDs, artifact paths, direct-tool outcomes, scenario-level failures, model accuracy, and unsupported-tool behavior. Do not claim an overall release pass when the evaluator’s suite is incomplete, semantic scoring is absent, the LLM is unavailable, or the overall scenario failed for unrelated agent behavior.

- [ ] **Step 6: Commit source changes and report the generated artifact location**

```powershell
git status --short
git diff --check
git log -3 --oneline
```

Commit only source/tests/docs. Leave generated runtime artifacts available locally for the report and explicitly state their paths.
