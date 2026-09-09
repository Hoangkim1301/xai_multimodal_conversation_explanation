# Automatic Vision Fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove the manual `LLM_SUPPORTS_VISION` setting and automatically try chat attachments with a safe text-only fallback.

**Architecture:** The thread-context module will always enrich the latest human message when the active chat owns an image. The agent node will invoke the configured provider once with that multimodal message and retry once with attachment-aware text only when the provider error specifically indicates unsupported image or multimodal input.

**Tech Stack:** Python 3.10+, LangChain messages, LangGraph runtime configuration, ChatOllama/OpenAI-compatible providers, pytest.

## Global Constraints

- Preserve server-owned, per-chat attachment resolution through `xai_thread_id`.
- Do not retry authentication, network, rate-limit, or unrelated provider failures.
- Explicit image-XAI calls must continue receiving the current server-owned `instance_id`.
- Use provider-compatible `image_url` content blocks as documented by LangChain.

---

### Task 1: Automatic enrichment and text-only fallback

**Files:**
- Modify: `backend/src/agent/thread_context.py`
- Modify: `backend/src/agent/nodes.py`
- Modify: `backend/tests/agent/test_thread_context.py`
- Modify: `backend/tests/agent/test_nodes.py`

**Interfaces:**
- Produces: `with_thread_image(messages, config) -> list[BaseMessage]`
- Produces: `with_attachment_unavailable_notice(messages, config) -> list[BaseMessage]`
- Produces: `is_unsupported_multimodal_error(exc) -> bool`
- Consumes: existing `get_active_image_instance_id(config) -> str | None`

- [ ] **Step 1: Write failing thread-context tests**

Add tests proving that `with_thread_image` enriches an attached image without an
enable flag, that no attachment is unchanged, that the fallback notice retains
the user's text, and that error classification accepts only explicit
image-capability errors.

- [ ] **Step 2: Run the focused tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/agent/test_thread_context.py -q -p no:cacheprovider
```

Expected: FAIL because the new helper names and signatures do not exist.

- [ ] **Step 3: Implement the thread-context helpers**

Rename the enrichment helper and remove its `enabled` argument. Add a text-only
notice to the latest human message without mutating graph state. Classify only
provider errors containing explicit unsupported-image or unsupported-multimodal
phrases.

- [ ] **Step 4: Write failing node retry tests**

Add one test where the first model invocation raises an unsupported-image error
and the second receives text-only attachment metadata, plus one test proving an
unrelated error is raised immediately without retry.

- [ ] **Step 5: Run the node tests and verify RED**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/agent/test_nodes.py -q -p no:cacheprovider
```

Expected: FAIL because `call_model` does not retry unsupported multimodal input.

- [ ] **Step 6: Implement one narrowly scoped retry**

Build original, enriched, and fallback message lists once per invocation.
Invoke with enriched messages first. Catch an exception only around the provider
call; retry exactly once with the fallback messages when
`is_unsupported_multimodal_error` returns true, otherwise re-raise.

- [ ] **Step 7: Verify Task 1**

Run:

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests/agent/test_thread_context.py backend/tests/agent/test_nodes.py backend/tests/agent/test_model_routing_single_llm.py -q -p no:cacheprovider
```

Expected: all selected tests pass.

### Task 2: Remove configuration and update project guidance

**Files:**
- Modify: `backend/src/config/settings.py`
- Modify: `backend/.env.example`
- Modify: `backend/AGENTS.md`

**Interfaces:**
- Removes: `Settings.llm_supports_vision`
- Consumes: automatic runtime behavior from Task 1

- [ ] **Step 1: Remove the obsolete setting**

Delete the `llm_supports_vision` field and `LLM_SUPPORTS_VISION` example entry.
Update backend guidance to describe automatic enrichment and text-only fallback.

- [ ] **Step 2: Run repository searches**

Run:

```powershell
rg -n "LLM_SUPPORTS_VISION|llm_supports_vision|with_thread_image_for_vision" backend
```

Expected: no matches.

- [ ] **Step 3: Run backend regression tests**

Run:

```powershell
.\scripts\test-backend.ps1 -Suite agent
```

Expected: agent suite passes.

- [ ] **Step 4: Run static checks**

Run:

```powershell
git diff --check
git status --short
```

Expected: no whitespace errors and only the planned files are modified.

- [ ] **Step 5: Commit the implementation**

```powershell
git add backend/src/agent/thread_context.py backend/src/agent/nodes.py backend/src/config/settings.py backend/.env.example backend/tests/agent/test_thread_context.py backend/tests/agent/test_nodes.py backend/AGENTS.md docs/superpowers/plans/2026-07-30-automatic-vision-fallback.md
git commit -m "fix: detect vision support automatically"
```
