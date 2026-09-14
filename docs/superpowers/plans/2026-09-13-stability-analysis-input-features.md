# Stability Analysis Input Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a static, shared input-feature block to the Stability Analysis tool card.

**Architecture:** Reuse the frontend's existing `getDisplayableInputFeatures` helper and the established card layout. The card will receive `args.instance`, filter technical identifiers centrally, and render the resulting entries before stability output details.

**Tech Stack:** React 18, AssistantUI `makeAssistantToolUI`, Tailwind CSS, Node's built-in test runner, Vite.

## Global Constraints

- Keep `makeAssistantToolUI` registration and the existing `result` normalization/loading guard unchanged.
- Display evaluated fields from `args.instance`; do not display technical `instance_id` or `model_id` values.
- Preserve existing stability result sections and dark-mode styling.
- Do not modify backend or runtime transport code.

---

### Task 1: Add shared feature rendering to Stability Analysis

**Files:**
- Modify: `frontend/src/utils/inputFeatures.js`
- Modify: `frontend/src/components/Explanation/HowToStillCard.jsx`
- Create: `frontend/tests/components/Explanation/howToStillLayout.test.js`
- Test: `frontend/src/utils/inputFeatures.test.js` if existing helper tests require the new assertions

**Interfaces:**
- Consumes: `getDisplayableInputFeatures(instance)` returning ordered `[key, value]` entries.
- Produces: a Stability Analysis card that accepts `args.instance` and renders a static `Input features` grid before `Current prediction`.

- [ ] **Step 1: Write the failing layout test**

Create `frontend/tests/components/Explanation/howToStillLayout.test.js` with source-level assertions:

```js
test("renders shared input features before the current prediction", () => {
  assert.match(cardSource, /getDisplayableInputFeatures\(args\?\.instance\)/);
  const featureIndex = cardSource.indexOf("{inputFeatures.length > 0 && (");
  const predictionIndex = cardSource.indexOf("Current prediction:");
  assert.ok(featureIndex >= 0, "static input feature block should exist");
  assert.ok(featureIndex < predictionIndex, "input features should precede current prediction");
});
```

- [ ] **Step 2: Run the new test and verify it fails**

Run from `frontend/`:

```powershell
npm test -- --test-name-pattern="renders shared input features before the current prediction"
```

Expected: FAIL because `HowToStillCard.jsx` does not yet consume the shared helper or render the feature block.

- [ ] **Step 3: Implement the minimal card and helper changes**

Import `getDisplayableInputFeatures`, change the tool render callback to `render: ({ args, result })`, and compute:

```jsx
const inputFeatures = getDisplayableInputFeatures(args?.instance);
```

Update the helper filter to exclude both technical identifiers:

```js
return Object.entries(instance).filter(([key]) => !["instance_id", "model_id"].includes(key));
```

Render the static definition-list grid directly after the title and before `Current prediction`, following the existing prediction-card classes.

- [ ] **Step 4: Run focused tests**

Run:

```powershell
npm test -- --test-name-pattern="Stability Analysis|input features"
```

Expected: PASS for the new order assertions and all existing input-feature/card layout tests.

- [ ] **Step 5: Run the complete frontend verification**

Run from `frontend/`:

```powershell
npm test
npm run build
git diff --check
```

Expected: all frontend tests pass, Vite produces a production build, and `git diff --check` reports no whitespace errors.
