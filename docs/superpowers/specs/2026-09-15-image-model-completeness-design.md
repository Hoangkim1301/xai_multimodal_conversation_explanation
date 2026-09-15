# Image Model Completeness Design

## Goal

Make the picture-model workflow fully testable by supplying a reproducible Kaggle-backed image model and making uploaded image training data usable by global explanation and performance tools.

## Current evidence

- The registered `mnist_model_scripted` and `cifar10_eager_cnn` models execute prediction, local explanation, and contrastive why-not explanation.
- Both image records have no `training_data_path`, so global explanation and performance correctly return their training-data errors.
- `get_global_explanation` reads image CSV data with `pandas` and passes each flattened row to `ImageExplainer.global_explain`, which requires image tensors. A raw Kaggle MNIST CSV therefore cannot currently satisfy that contract.
- `get_model_performance` assumes the target is the final CSV column when image feature metadata is absent. Kaggle's MNIST CSV places the label first, so the uploaded data must be normalized or parsed explicitly.
- TorchScript image models cannot expose the module hooks required by Grad-CAM, so global explanations need an occlusion-aggregation fallback.

## Recommended approach

Use the public-domain Kaggle MNIST-in-CSV dataset as the reproducible source. It contains 28x28 grayscale digits with 784 pixel values and a label for each sample. Train a small eager PyTorch CNN with the existing image contract: 28x28 input, grayscale channel, and MNIST mean/std normalization. Export a TorchScript model with labels `0` through `9`, register its preprocessing metadata, and retain a small deterministic fixture set for runtime tests.

The production change is a focused image-training-data adapter. It will infer the image tensor shape and label position from the model record and dataset metadata, reject malformed rows with a useful error, normalize pixel values consistently with the model, and provide:

1. image tensors to `ImageExplainer.global_explain`;
2. feature/label arrays to `compute_performance`; and
3. a canonical stored CSV representation whose target column is unambiguous.

The existing generic upload endpoint remains the entry point. The adapter is modality-aware and does not change tabular or text behavior. It will not add counterfactual or stability analysis for images; those tools remain intentionally unsupported for image models.

Global image explanation will use Grad-CAM for eager CNNs and fall back to occlusion aggregation for TorchScript models.

## Data flow

```text
Kaggle MNIST CSV
    -> validated canonical image CSV (pixels + final label)
    -> POST /upload/training-data
    -> registered model training_data_path
    -> image adapter
       -> tensor samples for global Grad-CAM
       -> X/y arrays for performance metrics
```

## Error handling

- Missing training data continues to return the existing actionable error.
- A CSV with the wrong number of pixel columns, non-numeric pixels, invalid labels, or unsupported dimensions returns an error from the tool instead of raising into the conversation stream.
- Pixel values are converted from 0-255 to the model's declared input scale and normalization exactly once.
- The model is never silently replaced or made active by the evaluation harness; registration and fixture setup are explicit.

## Verification

Automated tests will cover canonical CSV parsing, tensor shape and normalization, malformed-data errors, global image explanation with stored training data, and image performance metrics. Runtime verification will then:

- exercise every supported image tool against the new model with real digit fixtures;
- verify the two intentionally unsupported image tools return their documented errors;
- run all image-related smoke and extreme scenarios through the normal black-box evaluator;
- validate the resulting canonical artifacts and report scenario-level failures separately from image-engine failures; and
- confirm the existing MNIST and CIFAR models still pass their supported direct-tool smoke tests.

## Out of scope

- `get_llm_opinion` for images;
- image counterfactual generation or stability analysis;
- replacing the existing CIFAR model;
- adding a new upload protocol for arbitrary image directories; and
- changing the intentional removal of `explain_what_if`.
