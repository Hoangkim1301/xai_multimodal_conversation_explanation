# Prediction Sanity Check — Design Spec

**Date:** 2026-07-14
**Status:** Approved
**Scope:** Text and tabular modalities only

---

## Problem

When a user uploads a classifier (e.g., an SMS spam detector), the model may return predictions that are obviously wrong to a human. For example, an SMS containing "FREE MONEY CLICK HERE NOW" classified as "not spam" with low confidence. Currently, the agent blindly relays the model's prediction without any sanity check.

## Goal

Let the LLM automatically flag suspicious predictions by leveraging two signals:
1. The model's own confidence score (from `predict_proba`)
2. The LLM's common-sense understanding of the input content

## Approach

**Implicit prompt engineering** — no new tools, no graph changes, no frontend changes. The system prompt is updated to instruct the LLM to evaluate predictions and add inline warnings when suspicious.

## Design

### 1. System Prompt Update

**File:** `backend/src/config/prompts.py`

Add a new section to `SYSTEM_PROMPT` after the existing "Tool-use rules" block:

```
Prediction sanity check (text and tabular models only):
After calling get_prediction, evaluate whether the result makes sense:
1. Check the confidence score — if below 0.5, the prediction is uncertain.
2. Use your own judgment — does the predicted label match what you would
   expect given the input content? (e.g., "FREE MONEY CLICK HERE" classified
   as "not spam" is suspicious).
3. If you suspect the prediction is wrong, include a warning like:
   "Note: This prediction may be unreliable. [brief reason]"
   Always present the model's prediction first, then add the warning.
   Never override the model's prediction — just flag it.
4. Only apply this check for text and tabular models. For image models,
   skip the sanity check entirely.
```

### 2. What Does NOT Change

| Component | Status |
|-----------|--------|
| `get_prediction` tool return format | No change — already returns `confidence`, `all_probabilities` |
| Graph structure (`graph.py`) | No change — LLM already sees tool results in generate step |
| `AgentState` (`state.py`) | No change — no new state fields |
| Frontend components | No change — warning appears as inline text in LLM response |
| Other tools | No change — sanity check only applies to `get_prediction` results |

### 3. How It Works (Walkthrough)

**Example 1: Low confidence + suspicious content**
1. User: "Is this SMS spam? 'FREE MONEY CLICK HERE NOW'"
2. LLM calls `get_prediction({ text: "FREE MONEY CLICK HERE NOW" })`
3. Tool returns: `{ predicted_label: "not_spam", confidence: 0.3, modality: "text" }`
4. LLM responds: "The model predicts this is **not spam** (confidence: 30%). Note: This prediction may be unreliable — the message contains typical spam language ('FREE MONEY', 'CLICK HERE') and the confidence is low."

**Example 2: High confidence but obviously wrong**
1. User: "Is this SMS spam? 'Congratulations! You won a free iPhone! Click to claim'"
2. LLM calls `get_prediction({ text: "Congratulations! You won a free iPhone! Click to claim" })`
3. Tool returns: `{ predicted_label: "not_spam", confidence: 0.92, modality: "text" }`
4. LLM responds: "The model predicts this is **not spam** (confidence: 92%). Note: This prediction may be unreliable — despite the high confidence, the message contains classic spam patterns (prize claims, urgency, click prompt)."

**Example 3: Tabular — reasonable prediction**
1. User: "What does the model predict for this customer? { age: 35, income: 75000 }"
2. LLM calls `get_prediction({ age: 35, income: 75000 })`
3. Tool returns: `{ predicted_label: "approved", confidence: 0.87, modality: "tabular" }`
4. LLM responds: "The model predicts **approved** with 87% confidence." (No warning — prediction seems reasonable.)

### 4. Edge Cases

| Scenario | Behavior |
|----------|----------|
| Low confidence but correct prediction | LLM notes uncertainty but doesn't add a full warning |
| High confidence but wrong | LLM warns based on content judgment alone |
| Image model | Sanity check skipped entirely per prompt instruction |
| Model returns error | Error relayed as-is, no sanity check applies |
| Regressor (no classes) | LLM checks if the predicted value is in a plausible range for the feature values |

### 5. Limitations

- The sanity check is **advisory only** — it never overrides the model's prediction
- Quality depends on the LLM's judgment — not guaranteed to catch all suspicious predictions
- No structured output (no `suspicion_score` field) — purely inline text
- Cannot be tested automatically in a unit test (subjective LLM behavior)

## Testing Strategy

- **Manual smoke test:** Upload an SMS spam classifier, submit an obviously-spam message, verify the LLM adds a warning
- **Prompt regression:** Ensure the sanity check paragraph is present in `SYSTEM_PROMPT`
- **No unit tests** for the sanity check itself (LLM behavior is non-deterministic)

## Files to Modify

| File | Change |
|------|--------|
| `backend/src/config/prompts.py` | Add sanity check section to `SYSTEM_PROMPT` |
