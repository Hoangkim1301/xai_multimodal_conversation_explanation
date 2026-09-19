# Model Upload Metadata Inspection Design

**Date:** 2026-09-19
**Status:** Approved for implementation planning

## Goal

When a user selects a `.pkl` or `.pt` model, inspect the artifact on the backend and
prefill reliable model-upload metadata before the final upload. The user must be able
to review and edit every suggested value. Empty or uncertain values remain empty rather
than being presented as facts.

## Scope

The feature covers these upload-card fields:

- model name
- algorithm
- description
- training notes
- dataset name
- feature names and data types
- target labels
- image preprocessing settings

The existing final `POST /upload` registration flow remains authoritative. Inspection
must not register a model, alter `uploads/registry.json`, or persist user metadata.

## Inference policy

The backend returns a value only when it can identify a plausible source. Each value
includes a source and confidence so the UI can show a small `Detected` indicator without
claiming certainty.

| Field | Preferred source | Fallback | Policy |
|---|---|---|---|
| Model name | Filename stem | None | High-confidence convenience default |
| Algorithm | sklearn estimator or pipeline final step | Torch module class name when useful | Do not use generic `Pipeline` or `ScriptModule` as a strong algorithm claim |
| Target labels | `classes_` | Verified model metadata or output count | Preserve native label values as strings |
| Feature names/types | `feature_names_in_`, pipeline transformers, or explicit model metadata | None | Do not expose encoded transformer columns as raw user features without evidence |
| Dataset name | Embedded metadata when available | Filename stem | Mark filename fallback low confidence |
| Description | Embedded metadata only | None | Stay blank when unavailable |
| Training notes | Embedded metadata only | None | Stay blank when unavailable |
| Image preprocessing | Explicit serialized contract or narrowly verified legacy preset | None | Never infer color mode, padding, or normalization from architecture alone |

The current loader supports `.pt` as TorchScript via `torch.jit.load()` and `.pkl` as
pickle with a joblib fallback. The inspection path reuses that loader and the existing
model-detection helpers rather than duplicating deserialization logic.

## Backend design

Add a read-only inspection endpoint, `POST /upload/inspect`, accepting the same model
file constraints as `POST /upload`.

The endpoint will:

1. Validate extension, filename, and upload size.
2. Write the bytes to a uniquely named temporary file inside the configured upload
   directory or an equivalent managed temporary location.
3. Load the model through the existing extension-aware loader.
4. Build an inspection response containing suggested metadata and per-field
   `{value, source, confidence}` details.
5. Remove the temporary file on success and failure.

Inspection has the same pickle trust boundary as final upload. It must not be described
as a safe sandbox; the existing trusted-upload restriction and size limits remain in
force.

The final `POST /upload` continues to validate the user-edited `ModelMetadata`, apply
metadata hints, register the model, and persist the final metadata. Inspection results
are suggestions only and are never allowed to overwrite edited values server-side.

## Frontend design

`MetadataForm.jsx` will request inspection when a model file is selected. While it is
pending, the existing fields remain usable and the form shows a compact loading state.

For each non-empty suggested field:

- populate the current form value only when the user has not edited that field;
- display a small `Detected` indicator next to the label;
- keep the input enabled and editable;
- remove the indicator or mark the field as edited after manual changes;
- leave blank/unknown values untouched.

The frontend will not attempt to deserialize `.pkl` or `.pt` files. Existing CSV import
remains available and must continue to override or refine feature and target suggestions.

Image preprocessing fields remain validated by the current form. A detected contract
may prefill them, but missing or uncertain dimensions still block final image upload as
they do today.

The current `.pt`-based image-mode behavior is preserved. Any future support for eager
image models stored as `.pkl` must use backend modality detection and must not rely only
on the frontend file extension check.

## Error handling

- Inspection failure is non-fatal to form editing; show a concise warning and keep the
  normal editable form available.
- Invalid or unsupported artifacts retain the current final-upload error behavior.
- Temporary files are cleaned up in all paths.
- The final upload remains the only operation that changes the model registry.

## Testing

Backend tests will cover:

- sklearn classifier/pipeline inspection and class extraction;
- feature-name/type extraction where supported;
- TorchScript inspection and image-contract behavior;
- blank/unknown fields not being fabricated;
- inspection not registering a model or writing registry state;
- invalid files, size limits, and cleanup.

Frontend tests will cover:

- automatic inspection after file selection;
- population of detected values and `Detected` indicators;
- preservation of manual edits;
- blank suggestions leaving fields empty;
- inspection failure leaving the form usable;
- existing CSV import and image validation behavior.

## Non-goals

- Reconstructing training history from arbitrary pickle or TorchScript files.
- Inferring dataset descriptions or training notes from filenames.
- Treating model architecture as proof of image preprocessing.
- Replacing the existing metadata form or final upload contract.
- Making pickle deserialization safe for untrusted files.
