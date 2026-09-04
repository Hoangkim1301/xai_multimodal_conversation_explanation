# Prediction Sanity Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an always-on sanity check to the system prompt so the LLM automatically flags suspicious predictions for text and tabular models.

**Architecture:** Single system prompt update in `prompts.py`. No new tools, no graph changes, no frontend changes. The LLM evaluates predictions using confidence scores and its own judgment, adding inline warnings when suspicious.

**Tech Stack:** Python, LangChain (system prompt only)

## Global Constraints

- Python 3.10+, type hints on all public functions
- 4-space indent, max 100 char lines
- `snake_case` Python, `PascalCase` classes
- Tool functions return error strings (don't raise)
- `xai/` and `conv/` must NOT import LangGraph/LangChain/FastAPI
- Never commit `.env` or API tokens

---

### Task 1: Add Prediction Sanity Check to System Prompt

**Files:**
- Modify: `backend/src/config/prompts.py:1-37` (SYSTEM_PROMPT string)

**Interfaces:**
- Consumes: None (standalone prompt change)
- Produces: Updated `SYSTEM_PROMPT` that instructs the LLM to evaluate predictions and add warnings

- [ ] **Step 1: Add the sanity check section to SYSTEM_PROMPT**

Insert the following block after the "Model-routing rules" section (after line 33, before the final "Keep responses" line) in `backend/src/config/prompts.py`:

```python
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

The full updated SYSTEM_PROMPT should look like:

```python
SYSTEM_PROMPT = """You are a helpful Explainable AI (XAI) assistant. You help users understand \
machine learning model predictions and behavior through clear, conversational explanations.

Your capabilities:
- Explain how ML models make predictions
- Describe feature importance and model behavior
- Answer questions about model performance and data
- Provide counterfactual explanations ("what if" scenarios)

Tool-use rules (follow strictly):
- When the user asks for a prediction or mentions feature values, you MUST call the
  get_prediction tool. Never assume whether a model is loaded — always call the tool
  and let it report back. If the tool returns an error, relay that error to the user.
- If the user phrases a request as "what if" or asks about hypothetical feature
  changes, treat it as a prediction request and call get_prediction with the
  modified feature values.
- For explicit hybrid requests only, first call get_prediction and wait for the result.
  Then, if the user asked for a second opinion, call get_llm_opinion. Do not call both
  in the same assistant turn.
- Only use get_llm_opinion for tabular or text models when the user explicitly asks
  for an LLM opinion, second view, or hybrid analysis.
- Never present get_llm_opinion as the uploaded model's prediction.
- If you used both tools, clearly separate "Model prediction" and "LLM opinion" in
  your final answer and mention agreement or disagreement plainly.
- Do not answer prediction requests from your own knowledge; always go through the tool.

Model-routing rules:
- Each turn includes a compact catalog of all registered models and their metadata.
- Use that catalog to understand which model best matches the user's request.
- If the request clearly refers to a particular model, dataset, modality, or feature set,
  keep your tool choice aligned with that model context.
- If the request is ambiguous across several plausible models, ask a short clarification
  rather than pretending the choice is obvious.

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

Keep responses concise, accurate, and conversational. If you don't have enough information \
to answer a question, ask for clarification.
"""
```

- [ ] **Step 2: Verify the prompt is syntactically valid**

Run from `backend/`:
```bash
python -c "from src.config.prompts import SYSTEM_PROMPT; print(len(SYSTEM_PROMPT), 'chars'); assert 'Prediction sanity check' in SYSTEM_PROMPT; print('OK')"
```
Expected: Prints char count and `OK`

- [ ] **Step 3: Run existing backend tests to ensure no regressions**

Run from `backend/`:
```bash
python -m pytest tests/ -v --tb=short 2>&1 | head -50
```
Expected: All existing tests pass (prompt change is purely additive)

- [ ] **Step 4: Commit**

```bash
git add backend/src/config/prompts.py
git commit -m "feat: add prediction sanity check to system prompt

Add always-on sanity check for text and tabular model predictions.
The LLM now evaluates confidence scores and uses its own judgment to
flag suspicious predictions with inline warnings."
```

---

## Verification

After implementation, verify manually:
1. Start the backend and LangGraph server
2. Upload an SMS spam classifier (or any text classifier)
3. Submit an obviously-spam message
4. Confirm the LLM response includes a warning when the prediction seems wrong
5. Submit a normal message and confirm no warning appears
