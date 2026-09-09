# Milestone 3 Issue #15 Text E2E Verification Plan

> For the next coding agent: issue `#15` is not primarily a new component build. It is a proof task. The backend already contains text prediction and text local-explanation paths, but we still need a reproducible browser-to-backend verification path that demonstrates the full text flow with token highlighting.

## Goal

Prove that the complete text workflow works end to end:

1. upload a text classifier
2. predict on text input from chat
3. ask "why"
4. render token highlighting in the chat UI
5. confirm no browser/runtime errors

## Current State Snapshot

Observed in the repo:

- `backend/src/agent/tools/prediction/tool.py` already has a `_predict_text(...)` branch.
- `backend/src/agent/tools/local_expl/tool.py` already routes text models to `TextExplainer`.
- `backend/tests/agent/tools/test_prediction.py` already checks text prediction routing.
- `backend/tests/agent/tools/test_local_expl.py` already checks text explanation routing.
- `backend/tests/xai/test_text.py` contains reusable text-model behavior patterns, but a smoke-test artifact must satisfy the loader's text detection rules.
- `backend/src/models/loader.py` classifies a model as text if it has a `tokenizer` attribute or is a `transformers.Pipeline`.
- `frontend/src/components/Explanation/LocalExplanation.jsx` already renders text tokens and fallback highlighted text.

This means the missing piece is reproducible E2E proof, not core backend capability.

## Required Reading Before Edits

- Read root `AGENTS.md`.
- Read `frontend/AGENTS.md`.
- Read `backend/AGENTS.md` if you add backend scripts or tests.
- If you touch AssistantUI-facing code, fetch current docs first:
  - `https://www.assistant-ui.com/`
  - `https://www.assistant-ui.com/docs/runtimes/langgraph`

## Files Most Likely In Scope

- `backend/tests/xai/test_text.py`
- `backend/tests/agent/tools/test_prediction.py`
- `backend/tests/agent/tools/test_local_expl.py`
- `frontend/src/components/Explanation/LocalExplanation.jsx`
- `frontend/src/components/Upload/MetadataForm.jsx`
- `backend/src/models/metadata.py`

## Important Confirmed Gotcha

Text-model upload does not require tabular feature specs. `DatasetMetadata.feature_specs` defaults to an empty list, and `MetadataForm.jsx` can submit an empty Features field as long as `datasetName` is filled. For a text smoke test, the important metadata inputs are the dataset name and target classes, not fake tabular columns.

## Execution Plan

### Task 1: Make the smoke test reproducible

- [ ] Do not rely on a random local `.pkl` file on the machine.
- [ ] Do not use a plain sklearn `Pipeline` here, because the loader will classify it as tabular.
- [ ] Create a small, importable text-model helper that the pickle loader can restore.
- [ ] Generate a temporary uploadable `.pkl` artifact from that helper.

Recommended approach:

- Add a lightweight script under a clearly non-production location such as:
  - `backend/scripts/create_text_smoke_model.py`, or
  - `backend/tests/fixtures/create_text_smoke_model.py`
- The script should:
  - import a picklable class from `backend/src/models/text_smoke_model.py`
  - instantiate a tiny classifier with a `tokenizer` attribute and `predict_proba(...)`
  - use a deterministic positive/negative keyword heuristic or another very small text rule set
  - write a `.pkl` file into a temp or ignored location
  - optionally write a matching TXT corpus only if you need extra debugging

Suggested helper shape:

- `class TinyTextClassifier`
- `tokenizer = object()` or another small placeholder that makes `loader._detect_modality()` return text
- `classes_ = ["negative", "positive"]`
- `predict_proba(self, texts)` returns a 2D probability array for lists of strings
- `__module__` lives in a tracked source file so `pickle.load()` can import it later

Constraints:

- Do not commit generated `.pkl` outputs.
- Do not store test artifacts under tracked upload folders.
- Keep the helper deterministic so another agent can rerun it exactly.

### Task 2: Verify the backend contracts before opening the browser

- [ ] Run the targeted backend tests first:

```powershell
cd backend
pytest tests/agent/tools/test_prediction.py tests/agent/tools/test_local_expl.py tests/xai/test_text.py -v
```

- [ ] If any text-related contract fails here, fix that before attempting UI smoke tests.

Focus on these expectations:

- `get_prediction` returns `modality: "text"` for text models.
- `get_local_explanation` returns `tokens`, `weights`, and/or `highlighted_text`.
- Empty text input returns a friendly error instead of crashing.

### Task 3: Prepare the local app for manual E2E verification

- [ ] Start the FastAPI backend.
- [ ] Start the LangGraph server.
- [ ] Start the Vite frontend.
- [ ] Confirm the browser can reach the app before testing issue `#15`.

Example local run sequence:

```powershell
cd backend
uvicorn src.api.app:app --reload --port 8001
```

Then separately:

```powershell
cd backend
langgraph dev
```

```powershell
cd frontend
npm run dev
```

### Task 4: Upload the generated text model through the real UI

- [ ] Open the Models modal in the frontend.
- [ ] Upload the temporary `.pkl` created in Task 1.
- [ ] Fill metadata with values appropriate for text:
  - Model name: any clear label such as `Text Smoke Model`
  - Dataset name: required
  - Features: may be left empty for text
  - Target classes: set something explicit such as `negative, positive` if your trained pipeline is binary
- [ ] Confirm the model appears in the model list and is active.

If upload fails:

- Check the backend upload response.
- Confirm the pickled object is actually loadable by `loader.load_model(...)`.
- Confirm modality detection still identifies the model as text, not tabular.

### Task 5: Run the actual conversation smoke test

Use prompts that minimize ambiguity for the LLM tool-selection step.

Suggested prompt sequence:

1. `Predict the label for this text: "This movie was terrible."`
2. `Why did it predict that?`

If the first wording does not trigger the tool reliably, retry with:

1. `Use the model to classify this text: "This movie was terrible."`

Verification checklist:

- [ ] A prediction tool card appears for the first message.
- [ ] The prediction result contains a label and does not show an error.
- [ ] A local explanation tool card appears for the second message.
- [ ] Token highlighting is visible in the explanation card.
- [ ] Negative tokens are visually distinguishable from positive tokens.
- [ ] The browser console shows no React/runtime errors.
- [ ] The LangGraph/backend logs show text-tool execution rather than a tabular fallback.

### Task 6: Decide whether code changes are actually needed

Only patch code if the smoke test reveals a concrete failure.

Likely failure buckets:

- the model is detected as tabular instead of text because the helper lacks a `tokenizer` attribute or was not imported from a pickle-safe module
- the prediction path works but explanation rendering does not
- text explanation returns data, but the UI does not render it correctly
- the issue is already functionally complete and only needs evidence plus cleanup

If code changes are needed:

- [ ] keep them narrowly scoped to the failing path
- [ ] prefer fixing the real contract mismatch over adding fallback hacks
- [ ] rerun the targeted backend tests and `npm run build`

### Task 7: Leave closure evidence

Issue `#15` is a verification issue, so the final handoff matters as much as the code.

Capture these outputs in your final report:

- [ ] exact model-generation approach used
- [ ] exact chat prompts used
- [ ] whether prediction succeeded
- [ ] whether explanation succeeded
- [ ] whether token highlighting looked meaningful
- [ ] whether browser console stayed clean
- [ ] whether the issue can be closed now

## Definition of Done

- A reproducible text-model artifact can be generated locally without committing binaries.
- Targeted backend text tests pass.
- Frontend builds successfully with `npm run build`.
- The real chat flow demonstrates prediction plus token highlighting for a text example.
- The final handoff clearly states whether issue `#15` is complete or what exact blocker remains.

## Non-Goals

- Do not add a full browser E2E framework unless the repo already wants one.
- Do not commit `.pkl` files.
- Do not create fake tabular feature metadata for text models.
- Do not broaden the task into Milestone 4 evaluation work.
