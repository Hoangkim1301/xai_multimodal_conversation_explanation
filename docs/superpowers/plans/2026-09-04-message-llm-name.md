# Per-message conversational LLM name Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Persist the exact `AGENT_MODEL` used for each assistant response and display it beside that response's Copy action.

**Architecture:** Capture `settings.agent_model` at every assistant `AIMessage` creation boundary in `additional_kwargs.metadata.llm_name`. The nested metadata shape is required by the installed LangGraph-to-AssistantUI converter, which exposes it as AssistantUI message custom metadata. Compose a small frontend action-bar wrapper that reads the current assistant message's custom metadata and places `LLM: <name>` beside the existing Copy control.

**Tech Stack:** Python, LangChain `AIMessage`, LangGraph message state, React 18, AssistantUI 0.14, Vite.

## Global Constraints

- The metadata key is `llm_name` and the value is the exact configured `AGENT_MODEL` string.
- Changing configuration affects only messages generated afterward.
- Missing metadata is handled gracefully for old threads.
- Tool-call messages and user messages are not labeled as assistant answers.
- Do not put the label into message text or copied answer content.
- Preserve unrelated worktree changes and stage only intended paths.

---

### Task 1: Add generation-time LLM metadata to backend responses

**Files:**
- Modify: `backend/src/agent/message_utils.py`
- Modify: `backend/src/agent/nodes.py`
- Test: `backend/tests/agent/test_message_utils.py`
- Test: `backend/tests/agent/test_nodes.py`

**Interfaces:**
- Produce `add_llm_name_metadata(message: AIMessage, llm_name: str) -> AIMessage`, preserving existing `additional_kwargs` and nested `metadata` keys.
- `call_model` and `clarify_missing_args` call the helper with the current `settings.agent_model` when returning assistant messages.

- [ ] **Step 1: Write failing tests for metadata preservation and per-message capture**

Add tests that construct an `AIMessage` with existing metadata and assert the helper adds `llm_name` without removing other keys. Add a `call_model` test with a fake LLM returning an `AIMessage`, set `nodes.settings.agent_model` to `gpt-oss:120b`, call the node, change the setting to `qwen3:32b`, call again, and assert the two returned messages retain their respective names.

- [ ] **Step 2: Run the focused tests to verify the new assertions fail**

Run from `backend/`:

```powershell
python -m pytest tests/agent/test_message_utils.py tests/agent/test_nodes.py -q
```

Expected: FAIL because the helper and response metadata propagation do not yet exist.

- [ ] **Step 3: Implement the metadata helper**

In `message_utils.py`, merge metadata without mutating the source message:

```python
def add_llm_name_metadata(message: AIMessage, llm_name: str) -> AIMessage:
    additional_kwargs = dict(message.additional_kwargs)
    metadata = dict(additional_kwargs.get("metadata") or {})
    metadata["llm_name"] = llm_name
    additional_kwargs["metadata"] = metadata
    return message.model_copy(update={"additional_kwargs": additional_kwargs})
```

- [ ] **Step 4: Apply the helper at all assistant response boundaries**

In `nodes.py`, wrap the normalized response returned by `call_model` before returning it, and wrap LLM-generated or deterministic clarification responses in `clarify_missing_args`. Keep the value local to the returned message by reading `settings.agent_model` at that point; do not add a mutable state-level current-model field.

- [ ] **Step 5: Run the focused backend tests**

Run the same pytest command. Expected: PASS, including the setting-change regression.

- [ ] **Step 6: Commit the backend change**

```powershell
git add backend/src/agent/message_utils.py backend/src/agent/nodes.py backend/tests/agent/test_message_utils.py backend/tests/agent/test_nodes.py
git commit -m "feat: persist llm name on assistant messages"
```

### Task 2: Render the stored LLM name beside Copy

**Files:**
- Modify: `frontend/src/components/Chat/AssistantReasoningMessage.jsx`

**Interfaces:**
- Consume current assistant message custom metadata through the installed AssistantUI message hook (`useMessage((state) => state.metadata.custom)`).
- Preserve the existing `AssistantActionBar` behavior and Copy semantics.

- [ ] **Step 1: Replace the bare action bar with a composed footer**

Import `useMessage`, create an action-bar component that reads `metadata.custom.llm_name`, renders a compact non-button label only when it is a non-empty string, and renders `<AssistantActionBar />` alongside it in a flex container. Keep the label outside the message content so copying remains answer-only.

- [ ] **Step 2: Build the frontend**

Run from `frontend/`:

```powershell
npm run build
```

Expected: Vite build succeeds with no JSX or package API errors.

- [ ] **Step 3: Commit the frontend change**

```powershell
git add frontend/src/components/Chat/AssistantReasoningMessage.jsx
git commit -m "feat: show llm name beside assistant copy action"
```

### Task 3: Run release-focused verification

**Files:**
- No source changes expected.

- [ ] **Step 1: Run backend agent tests**

Run from `backend/`:

```powershell
python -m pytest tests/agent -q
```

Expected: PASS.

- [ ] **Step 2: Run frontend build**

Run from `frontend/`:

```powershell
npm run build
```

Expected: PASS.

- [ ] **Step 3: Check patch formatting and inspect status**

Run from the repository root:

```powershell
git diff --check
git status --short
```

Expected: no whitespace errors; only the intended commits/files are present, with unrelated pre-existing work preserved.
