# Stream Agent Reasoning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow LangGraph to forward provider reasoning deltas to the existing AssistantUI reasoning block while keeping tool-result execution non-streaming.

**Architecture:** Keep the existing graph, frontend runtime, message normalization, and `ToolNode.invoke()` unchanged. Pass the LangGraph `RunnableConfig` into the agent LangChain model invocation so the existing `messages` stream can observe the model output. The OpenAI-compatible raw client path remains unchanged unless verification proves the configured provider requires a separate path.

**Tech Stack:** Python, LangGraph, LangChain chat models, pytest, React/Vite, AssistantUI.

## Global Constraints

- Stream only the agent model output.
- Do not re-enable tool-result streaming.
- Preserve tool-call accumulation and routing.
- If the configured provider does not expose reasoning deltas, retain completed reasoning behavior.
- Do not add a custom frontend streaming protocol unless the native LangGraph path fails verification.

---

### Task 1: Prove config propagation for agent model streaming

**Files:**
- Modify: `backend/tests/agent/test_nodes.py`
- Modify: `backend/src/agent/nodes.py:143-156`

**Interfaces:**
- Consumes: `call_model(state, config, writer)` and the bound LangChain model's `invoke(messages, config=...)` interface.
- Produces: An agent invocation that receives the active LangGraph `RunnableConfig`; fallback invocation receives it as well.

- [ ] **Step 1: Write the failing test**

Add a test double whose `invoke` accepts `config` and records it. Call `call_model` with a sentinel config and assert the recorded config is the same sentinel. Keep the test provider set to `ollama`, so it exercises the existing LangChain path.

```python
def test_call_model_passes_langgraph_config_to_llm(monkeypatch):
    captured = {}

    class ConfigAwareModel:
        def invoke(self, messages, config=None):
            captured["config"] = config
            return AIMessage(content="done")

    sentinel_config = {"configurable": {"thread_id": "thread-1"}}
    monkeypatch.setattr(nodes, "build_runtime_model_catalog", lambda: [])
    monkeypatch.setattr(nodes, "create_llm", lambda: object())
    monkeypatch.setattr(nodes, "bind_tools", lambda llm: ConfigAwareModel())
    monkeypatch.setattr(nodes.settings, "llm_provider", "ollama")

    call_model(
        {"messages": [HumanMessage(content="Hello")]},
        sentinel_config,
        lambda event: None,
    )

    assert captured["config"] is sentinel_config
```

- [ ] **Step 2: Run the test to verify it fails**

Run from `backend/`:

```powershell
python -m pytest tests/agent/test_nodes.py::test_call_model_passes_langgraph_config_to_llm -q
```

Expected: FAIL because `call_model` currently invokes the model without passing `config`.

- [ ] **Step 3: Write the minimal implementation**

Change only the LangChain agent calls in `backend/src/agent/nodes.py`:

```python
response = llm.invoke(messages, config=config)
```

and in the unsupported-image fallback:

```python
response = llm.invoke(fallback_messages, config=config)
```

Do not change `_tool_node.invoke`, tool-result handling, message normalization, or graph routing.

- [ ] **Step 4: Run the focused tests to verify they pass**

Run:

```powershell
python -m pytest tests/agent/test_nodes.py -q
```

Expected: PASS, including the existing multimodal fallback tests after updating only test doubles that intentionally model the LangChain `invoke` signature.

- [ ] **Step 5: Commit**

```powershell
git add backend/src/agent/nodes.py backend/tests/agent/test_nodes.py
git commit -m "feat: stream agent reasoning through LangGraph"
```

### Task 2: Verify native stream compatibility

**Files:**
- Inspect: `frontend/src/hooks/useLangGraphRuntime.js`
- Inspect: `frontend/src/components/Chat/AssistantReasoningMessage.jsx`

**Interfaces:**
- Consumes: LangGraph `messages` events produced by the agent model invocation.
- Produces: No frontend code change unless the existing runtime drops reasoning deltas.

- [ ] **Step 1: Run the backend graph streaming smoke test**

Use the existing configured services and capture one run's `messages` events. Confirm that at least one event arrives before the final graph update and that its metadata identifies the `agent` node.

- [ ] **Step 2: Build the frontend**

Run from `frontend/`:

```powershell
npm run build
```

Expected: PASS with no frontend changes.

- [ ] **Step 3: Verify the tool path remains non-streaming**

Confirm `backend/src/agent/tools/runner.py` still calls `_tool_node.invoke(tool_state, config)` and no tool-streaming option was added.

- [ ] **Step 4: Commit only if frontend verification required a minimal adapter**

If native AssistantUI handling works, do not change frontend files. If it does not, stop and report the exact event-shape mismatch before adding a custom adapter.

## Final verification

Run from `backend/`:

```powershell
python -m pytest tests/agent -q
```

Run from `frontend/`:

```powershell
npm run build
```

Inspect:

```powershell
git diff --check
git status --short
```
