# Model Routing Organization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorder private helpers above public functions in `model_routing.py` and label both sections for easier reading.

**Architecture:** Keep the existing module, signatures, logic, and imports unchanged. Move only the six underscore-prefixed helper definitions into a helper section above the four public functions, then validate syntax and inspect the diff.

**Tech Stack:** Python 3.10+, existing backend module layout, `py_compile`.

## Global Constraints

- Keep all runtime behavior, signatures, imports, and data flow unchanged.
- Preserve existing unrelated working-tree changes in the file.
- Use `# Helper functions` and `# Main functions` section comments.

---

### Task 1: Reorganize Model Routing Functions

**Files:**
- Modify: `backend/src/agent/model_routing.py`

**Interfaces:**
- Consumes: Existing private helpers `_invoke_router_llm`, `_router_system_prompt`, `_router_user_prompt`, `_resolve_candidates`, `_candidate_payload`, and `_last_user_text`.
- Produces: The same public functions and signatures: `build_runtime_model_catalog`, `should_route_tool_call`, `route_model_for_state`, and `maybe_activate_selected_model`.

- [ ] **Step 1: Move private helper definitions**

Place the six existing underscore-prefixed function definitions immediately before the public functions. Do not alter their bodies, signatures, imports, or call sites.

- [ ] **Step 2: Add section comments**

Add:

```python
# Helper functions
```

before `_invoke_router_llm`, and:

```python
# Main functions
```

before `build_runtime_model_catalog`.

- [ ] **Step 3: Run the syntax check**

Run from the repository root:

```powershell
python -m py_compile backend/src/agent/model_routing.py
```

Expected: exit code `0` with no output.

- [ ] **Step 4: Review the diff**

Run:

```powershell
git diff -- backend/src/agent/model_routing.py
```

Expected: the diff shows only function movement and the two section comments, while preserving the pre-existing logging changes.
