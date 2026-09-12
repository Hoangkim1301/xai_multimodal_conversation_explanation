# Get Prediction Card Layout Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Update the existing `get_prediction` AssistantUI card so its title is explicit and its model input values are always visible.

**Architecture:** Keep the existing `makeAssistantToolUI` registration and result normalization. Add a small pure helper for extracting displayable instance entries, render those entries as a static semantic definition list, and place the block immediately below the card title.

**Tech Stack:** React 18, Vite 5, Tailwind CSS, Node built-in test runner.

## Global Constraints

- Preserve unrelated dirty and untracked work in the shared workspace.
- Do not change backend tool contracts or migrate AssistantUI tool registration.
- Keep the existing loading skeleton, error state, confidence formatting, and probability rendering.
- Hide only the technical `instance_id` field from the user-facing feature list.

---

### Task 1: Make the prediction card layout explicit and testable

**Files:**
- Create: `frontend/src/utils/inputFeatures.js`
- Create: `frontend/tests/utils/inputFeatures.test.js`
- Modify: `frontend/src/components/Explanation/PredictionCard.jsx`

**Interfaces:**
- `getDisplayableInputFeatures(instance)` in `frontend/src/utils/inputFeatures.js` consumes an unknown tool argument value and produces an array of `[key, value]` entries suitable for rendering.
- `PredictionCard.jsx` consumes that array and renders the title, result, static inputs, and probabilities in the approved order.

- [x] **Step 1: Write the failing helper tests**

```js
import test from "node:test";
import assert from "node:assert/strict";
import { getDisplayableInputFeatures } from "../../src/utils/inputFeatures.js";

test("returns tabular feature entries and excludes instance_id", () => {
  assert.deepEqual(
    getDisplayableInputFeatures({ age: 48, blood_pressure: 130, instance_id: "img-1" }),
    [["age", 48], ["blood_pressure", 130]],
  );
});

test("returns no entries for missing or non-object instances", () => {
  assert.deepEqual(getDisplayableInputFeatures(undefined), []);
  assert.deepEqual(getDisplayableInputFeatures("free text"), []);
  assert.deepEqual(getDisplayableInputFeatures([]), []);
});
```

- [x] **Step 2: Run the focused test and verify it fails**

Run from `frontend/`:

```powershell
node --test tests/utils/inputFeatures.test.js
```

Expected: FAIL because `inputFeatures.js` does not yet export the helper.

- [x] **Step 3: Implement the pure extraction helper**

```js
export function getDisplayableInputFeatures(instance) {
  if (!instance || typeof instance !== "object" || Array.isArray(instance)) {
    return [];
  }

  return Object.entries(instance).filter(([key]) => key !== "instance_id");
}
```

- [x] **Step 4: Run the helper test and verify it passes**

Run from `frontend/`:

```powershell
node --test tests/utils/inputFeatures.test.js
```

Expected: both tests PASS.

- [x] **Step 5: Update the React card with the approved order**

In `PredictionCard.jsx`, import `getDisplayableInputFeatures`, derive
`inputFeatures` from `args?.instance`, change the eyebrow text to
`get prediction`, render the static `<dl>` grid immediately below the title,
keep the predicted label and confidence after it, and keep the probability
block last. Preserve the existing `!data`, `data.error`, and probability guards.

- [x] **Step 6: Run focused frontend tests and build**

Run from `frontend/`:

```powershell
node --test src/utils/*.test.js tests/utils/inputFeatures.test.js
npm run build
```

Expected: all Node tests pass and Vite exits with code 0.

- [x] **Step 7: Inspect the diff and whitespace**

Run from the repository root:

```powershell
git diff --check
git diff -- frontend/src/components/Explanation/PredictionCard.jsx frontend/src/utils/inputFeatures.js frontend/tests/utils/inputFeatures.test.js
```

Confirm the diff is limited to the requested card and its focused helper test.
