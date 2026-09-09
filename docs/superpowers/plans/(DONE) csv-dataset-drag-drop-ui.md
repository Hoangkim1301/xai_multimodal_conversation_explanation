# Plan: Add drag-and-drop CSV training-data upload in the model modal

STATUS: Implemented and Tested (Opencode 07 June 26)

## Goal
When a user uploads a new model `.pkl`, let them also upload the CSV file that was used to train that model. Both file pickers should support drag-and-drop and click-to-browse.

## Current State
- `frontend/src/components/Upload/ModelUpload.jsx` already supports drag and drop for model files.
- `frontend/src/components/Upload/MetadataForm.jsx` currently imports CSV only through a hidden file input triggered by the "Import from CSV" button.
- The CSV flow already parses rows, infers feature dtypes, and auto-fills `featuresRaw` and `targetClasses`.
- The backend already exposes `POST /upload/training-data`, but the frontend does not currently call it.

## Scope
- Frontend-only change.
- Reuse the existing backend training-data endpoint.
- Keep the existing `.pkl` upload flow intact, but make the model and CSV flows feel like one upload experience.

## Implementation Steps
1. Add a second visible upload area for training CSV in the model modal, separate from the `.pkl` model drop zone.
2. Reuse the current CSV parsing logic so the CSV can still prefill `featuresRaw` and `targetClasses`.
3. Add drag-and-drop and click-to-browse support for the training CSV area.
4. Store the selected CSV file in component state so it can be uploaded after the model upload succeeds.
5. Add a frontend API wrapper for `POST /upload/training-data` that accepts `model_id` and `file`.
6. Change the submit flow to be sequential:
   - upload the `.pkl` model first
   - use the returned `model_id`
   - upload the training CSV next
7. Decide what happens if the model upload succeeds but the CSV upload fails:
   - show a clear error
   - keep the model registered
   - leave the CSV state intact so the user can retry
8. Reset model and CSV state cleanly only after both uploads succeed.

## UX Notes
- The CSV area should be visually distinct from the model upload area so users do not confuse the two uploads.
- Keep the helper text explicit, for example: "Drop training CSV here or click to browse".
- Preserve the current manual override path, so users can still edit parsed feature definitions after import.
- If the CSV is only used for training-data upload and metadata derivation, make that relationship clear in the label or helper text.

## Verification
- Dragging a `.pkl` file still selects the model file.
- Dragging a training `.csv` file into the new CSV area fills the CSV-derived fields.
- Clicking the browse control still works for both upload paths.
- Uploading the model then the CSV succeeds end-to-end and registers the training data under that model.
- If CSV upload fails after model upload, the model remains available and the error is visible.
- Run the frontend build after the change to confirm the modal still compiles.

## Open Question
- Whether the CSV helper should also accept `.txt` files. The backend training-data endpoint accepts `.csv` and `.txt`, so the UI could support both if we want parity.
