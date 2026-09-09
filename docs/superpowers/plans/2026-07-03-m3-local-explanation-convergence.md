# Milestone 3 Issues #12 and #13 Convergence Plan

> For the next coding agent: this plan is intentionally written as an audit-plus-implementation handoff. Issue `#12` appears largely implemented already, while issue `#13` looks like a child issue that was folded into `#12`. The job here is to verify the current code against the issue contract, patch the real gaps, and leave a clean recommendation on whether `#13` should stay open.

## Goal

Confirm that the unified local explanation UI fully satisfies issue `#12` and absorbs issue `#13` without regressions for tabular, image, or text local explanations.

## Current State Snapshot

Observed in the repo:

- `frontend/src/components/Explanation/LocalExplanation.jsx` already exists and contains `GradCamView`, `TextView`, `ShapView`, `LoadingSkeleton`, and `ErrorCard`.
- `frontend/src/App.jsx` already registers `LocalExplanationToolUI` as a sibling of `<Thread />`.
- A separate `ShapExplanation.jsx` component does not appear to exist anymore.
- Backend tests already cover text/image/tabular result shapes for `get_local_explanation` and text prediction support.

This means the likely work is not "build from scratch". It is "verify and finish".

## Required Reading Before Edits

- Read root `AGENTS.md`.
- Read `frontend/AGENTS.md`.
- If you touch AssistantUI usage, fetch current official docs first:
  - `https://www.assistant-ui.com/`
  - `https://www.assistant-ui.com/docs/runtimes/langgraph`
  - `https://www.npmjs.com/package/@langchain/langgraph-sdk`

## Files Most Likely In Scope

- `frontend/src/components/Explanation/LocalExplanation.jsx`
- `frontend/src/App.jsx`
- `backend/tests/agent/tools/test_local_expl.py`
- `backend/tests/agent/tools/test_prediction.py`
- `frontend/AGENTS.md`

## Known Likely Gap

`LocalExplanation.jsx` dispatches to the image view when either `result.heatmap_b64` or `result.overlay_b64` exists, but `GradCamView` currently only renders `overlay_b64`. If the backend ever returns `heatmap_b64` without `overlay_b64`, the card will route to the image view but show no image. That is the first thing to verify.

Because `backend/src/xai/image.py` currently returns both image keys, this may already be a non-issue in practice. Treat it as a verification target first, not an assumed bug.

## Execution Plan

### Task 1: Re-audit issue `#12` against live code

- [ ] Open issue `#12` and compare each acceptance criterion with the current implementation.
- [ ] Confirm whether issue `#13` has any remaining requirement not already covered inside `LocalExplanation.jsx`.
- [ ] Write down a short pass/fail checklist before editing anything.

Minimum checklist:

- [ ] Unified component exists.
- [ ] Grad-CAM image renders from backend payload.
- [ ] Text tokens render with signed color intensity.
- [ ] SHAP chart still renders from `plot_json`.
- [ ] Loading skeleton appears when `result` is undefined.
- [ ] Error state appears when `result.error` exists.
- [ ] Tool UI is registered for `get_local_explanation`.

### Task 2: Patch only the verified gaps

- [ ] In `LocalExplanation.jsx`, make the image source robust:
  - Prefer `overlay_b64` when present.
  - Fall back to `heatmap_b64` when `overlay_b64` is missing.
- [ ] Keep the current shape-based dispatcher unless the audit proves it is incorrect.
- [ ] Do not introduce a new component split unless the existing file has become unmaintainable.
- [ ] Keep the existing `!result` guard and `result.error` handling.

Suggested implementation detail for the image view:

```jsx
const imageB64 = result.overlay_b64 || result.heatmap_b64 || null;
const imageSrc = imageB64 ? `data:image/png;base64,${imageB64}` : null;
```

Then render the `<img>` only when `imageSrc` exists.

### Task 3: Add or adjust targeted regression coverage only where it helps

- [ ] If there is no frontend test harness, do not invent one just for this issue.
- [ ] If you add tests, keep them cheap and contract-focused.
- [ ] Prefer backend-side contract tests only if they help confirm the UI assumptions.

Useful backend checks already present:

- `backend/tests/agent/tools/test_local_expl.py`
- `backend/tests/agent/tools/test_prediction.py`

Only add new tests if you discover a missing contract, for example:

- image explanation may return `heatmap_b64` without `overlay_b64`
- text explanation may return fallback `highlighted_text` without token arrays

### Task 4: Verify in the repo's supported way

- [ ] Run targeted backend tests:

```powershell
cd backend
pytest tests/agent/tools/test_local_expl.py tests/agent/tools/test_prediction.py -v
```

- [ ] Build the frontend:

```powershell
cd frontend
npm run build
```

- [ ] If the build passes, do one manual UI sanity check with a known model/result flow if the environment is available.

### Task 5: Decide the issue relationship cleanly

After verification, leave a short implementation note for the human owner or in your final handoff:

- [ ] If issue `#13` is fully subsumed by `#12`, recommend closing `#13` as redundant or converting it into a tracking note.
- [ ] If any unique acceptance criterion from `#13` still fails, call that out explicitly instead of closing it by assumption.

## Definition of Done

- `LocalExplanation.jsx` satisfies all live requirements from issue `#12`.
- No regression appears in tabular, text, or image rendering.
- `npm run build` succeeds.
- Targeted backend tests pass.
- The handoff clearly states whether issue `#13` should remain open.

## Non-Goals

- Do not redesign the explanation cards.
- Do not rewrite the AssistantUI runtime.
- Do not add a new frontend test framework.
- Do not close GitHub issues unless explicitly asked to perform repo management.

## Final Handoff Format

When you finish, report:

1. What was already implemented before you touched it.
2. What gap you found and fixed.
3. Which verification commands passed.
4. Whether `#13` should be closed, kept open, or rewritten.
