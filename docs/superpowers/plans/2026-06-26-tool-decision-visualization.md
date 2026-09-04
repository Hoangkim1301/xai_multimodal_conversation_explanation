# Tool Decision Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Show the user which tool the LLM selected during the SIMXAI decision step, visible in the chat UI as a live status indicator while the agent is processing.

**Architecture:** Three backend LangGraph nodes (`call_model`, tools wrapper) emit step-label custom events via `StreamWriter` → frontend's LangGraph stream wrapper intercepts `ns: "step"` events → module-level store feeds `useSyncExternalStore` → new `<StepIndicator />` component renders the current step label, replacing the generic `<LoadingIndicator />`.

**Tech Stack:** LangGraph `StreamWriter`, React `useSyncExternalStore`, Tailwind CSS

## Global Constraints

- Backend Python 3.10+, type hints on all public functions
- Frontend JavaScript (not TypeScript), functional components only
- `RunnableConfig` and `StreamWriter` already imported in `nodes.py` (lines 8-9)
- The `generate_conversation_title` pattern (line 273-290 of `nodes.py`) is the established precedent for custom event streaming
- Custom events flow as `chunk.event === "custom"` with dot-delimited `ns` namespaces (existing: `thread_title`, new: `step`)
- The stream wrapper in `useLangGraphRuntime.js` already intercepts custom events in an async generator (lines 29-53)
- Tests run via `pytest` from the `backend/` directory (configured in `pyproject.toml`)

---

### Task 1: Backend — Emit step events from `call_model` node

**Files:**
- Modify: `backend/src/agent/nodes.py:131-157`
- No test changes needed (existing tests use `mock_call_model`, not the real `call_model`)

**Interfaces:**
- Consumes: `AgentState`, `RunnableConfig`, `StreamWriter` (injected by LangGraph)
- Produces: Custom events in stream with shape `{ns: "step", data: {step: string, label: string, tool?: string}}`

- [ ] **Step 1: Read the current `call_model` function**

The current signature is:
```python
def call_model(state: AgentState) -> dict:
```

It needs `config: RunnableConfig` and `writer: StreamWriter` added for LangGraph injection, plus step event emissions.

- [ ] **Step 2: Modify `call_model` signature and add step events**

Change the function signature and add `writer` calls:

```python
def call_model(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Single LLM node: prepend system prompt and call the model.

    Emits step events to the frontend via StreamWriter:
    - "analyzing" before LLM call
    - "tool_selected" after LLM returns if tool_calls present
    """
    # Emit analyzing step immediately (before LLM call blocks)
    writer({"ns": "step", "data": {"step": "analyzing", "label": "Analyzing your query..."}})

    messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
    provider = settings.llm_provider.lower().strip()

    if provider in _OPENAI_COMPATIBLE_PROVIDERS:
        response = _invoke_openai_compatible(messages)
    else:
        llm = bind_tools(_create_llm())
        response = llm.invoke(messages)

    # After LLM returns — emit tool_selected if the model chose a tool
    if response.tool_calls:
        tool_names = [tc["name"] for tc in response.tool_calls]
        first_tool = tool_names[0]
        writer({
            "ns": "step",
            "data": {
                "step": "tool_selected",
                "label": f"Using: {first_tool}",
                "tool": first_tool,
            }
        })
        clean_content = message_content_to_text(response.content) if response.content else ""
        response = response.model_copy(update={"content": clean_content})
    else:
        response = normalize_ai_message_content(response)

    return {"messages": [response]}
```

Changes from original:
- Line 131: `def call_model(state: AgentState) -> dict:` → `def call_model(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:`
- Lines 137-139: Insert `writer(...)` call before messages list construction
- Lines 152-156: Insert `writer(...)` call inside the `if response.tool_calls:` block (before `clean_content = ...` on the original line 153)
- Existing line 143 (`response = normalize_ai_message_content(response)`) remains unchanged in the `else` branch

- [ ] **Step 3: Run existing tests to confirm no regression**

```bash
cd backend
pip install -e ".[dev]" 2>&1 | tail -5
pytest tests/agent/test_graph.py tests/agent/test_nodes.py -v
```

Expected: All existing tests pass. The `mock_call_model` functions in `test_graph.py` are unaffected because they are local mocks, not the real `call_model`.

---

### Task 2: Backend — Create `run_tools` wrapper and update graph

**Files:**
- Create: `backend/src/agent/tools/runner.py` (new wrapper function)
- Modify: `backend/src/agent/graph.py:33-37` (register wrapper instead of bare ToolNode)
- Modify: `backend/src/agent/graph.py:4` (add import for new wrapper)
- Test: `backend/tests/agent/test_graph.py` (new test for step emission)

**Interfaces:**
- Consumes: `AgentState`, `RunnableConfig`, `StreamWriter`
- Produces: Custom event `{ns: "step", data: {step: "running_tool", label: string, tool: string}}`
- Returns: `dict` with `"messages"` key containing `list[ToolMessage]` (same as ToolNode)

- [ ] **Step 1: Write the failing test**

Add to `backend/tests/agent/test_graph.py` after the last test:

```python
# ---------------------------------------------------------------------------
# Tests — step event emission from run_tools wrapper
# ---------------------------------------------------------------------------


def test_run_tools_emits_step_event(iris_record):
    """run_tools should call writer with step data before executing tools.

    Tests the function directly (not through the graph) by passing a mock
    writer — same pattern as test_nodes.py::TestGenerateConversationTitle.
    """
    from src.agent.tools.runner import run_tools

    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_step_001",
                "name": "get_prediction",
                "args": {
                    "instance": {
                        "sepal_length": 5.1,
                        "sepal_width": 3.5,
                        "petal_length": 1.4,
                        "petal_width": 0.2,
                    }
                },
                "type": "tool_call",
            }
        ],
    )

    events = []

    def record_writer(data):
        events.append(data)

    state: AgentState = {
        "messages": [HumanMessage(content="Predict."), tool_call_msg],
    }
    config = {"configurable": {"thread_id": "test-step-001"}}

    result = run_tools(state, config, record_writer)

    # Verify step event was emitted
    assert len(events) == 1
    step_event = events[0]
    assert step_event["ns"] == "step"
    assert step_event["data"]["step"] == "running_tool"
    assert step_event["data"]["tool"] == "get_prediction"
    assert step_event["data"]["label"] == "Running: get_prediction"

    # Verify tool actually ran and produced a prediction
    assert "messages" in result
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/agent/test_graph.py::test_run_tools_emits_step_event -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'src.agent.tools.runner'`

- [ ] **Step 3: Create `backend/src/agent/tools/runner.py`**

```python
"""Tool execution wrapper with step event emission."""

from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode
from langgraph.types import StreamWriter

from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS


def run_tools(state: AgentState, config: RunnableConfig, writer: StreamWriter) -> dict:
    """Execute tool calls and emit a step event to the frontend.

    Wraps LangGraph's ToolNode to emit a ``running_tool`` custom event
    before delegating to the actual tool executor. The frontend uses
    this event to display "Running: tool_name" in the step indicator.
    """
    # Extract tool names from the last message's tool_calls
    tool_names: list[str] = []
    messages = state.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "tool_calls") and last.tool_calls:
            tool_names = [tc["name"] for tc in last.tool_calls]

    name = tool_names[0] if tool_names else "tool"
    writer({
        "ns": "step",
        "data": {
            "step": "running_tool",
            "label": f"Running: {name}",
            "tool": name,
        },
    })

    tool_node = ToolNode(TOOLS)
    return tool_node.invoke(state, config)


__all__ = ["run_tools"]
```

- [ ] **Step 4: Update `backend/src/agent/graph.py` to use the wrapper**

Current imports (lines 1-11):
```python
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.nodes import (
    call_model,
    clarify_missing_args,
    generate_conversation_title,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.agent.tools.registry import TOOLS
```

Replace with:
```python
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import tools_condition

from src.agent.nodes import (
    call_model,
    clarify_missing_args,
    generate_conversation_title,
    validate_tool_args,
)
from src.agent.state import AgentState
from src.agent.tools.runner import run_tools
```

Change line 36:
```python
builder.add_node("tools", ToolNode(TOOLS))
```
To:
```python
builder.add_node("tools", run_tools)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
pytest tests/agent/test_graph.py tests/agent/test_nodes.py -v
```

Expected: ALL tests pass (including the new one).

---

### Task 3: Frontend — Create step store module

**Files:**
- Create: `frontend/src/lib/agentStep.js`

- [ ] **Step 1: Create the module-level store**

```javascript
/**
 * Module-level step store for the agent's current action step.
 *
 * Uses `useSyncExternalStore` pattern for React integration:
 *   const step = useSyncExternalStore(subscribeToAgentStep, getAgentStep);
 *
 * The stream wrapper (useLangGraphRuntime.js) calls setAgentStep() when
 * it receives custom step events from the backend LangGraph nodes.
 */

let _currentStep = null;
const _listeners = new Set();

export function getAgentStep() {
  return _currentStep;
}

export function subscribeToAgentStep(listener) {
  _listeners.add(listener);
  return () => {
    _listeners.delete(listener);
  };
}

export function setAgentStep(step) {
  _currentStep = step;
  _listeners.forEach((fn) => fn(step));
}

export function clearAgentStep() {
  _currentStep = null;
  _listeners.forEach((fn) => fn(null));
}
```

---

### Task 4: Frontend — Intercept step events in stream wrapper

**Files:**
- Modify: `frontend/src/hooks/useLangGraphRuntime.js:30-52`

- [ ] **Step 1: Read the current stream wrapper code**

The current handler at lines 29-53 of `useLangGraphRuntime.js`:

```javascript
return (async function* () {
  for await (const chunk of response) {
    if (
      chunk.event === "custom" &&
      chunk.data?.ns === "thread_title" &&
      externalId
    ) {
      const title = chunk.data.data?.title;
      if (title) {
        try {
          await client.threads.update(externalId, {
            metadata: { title },
          });
        } catch {
          // Best-effort — title should not block the conversation
        }
        // Don't yield — consumed here so it doesn't trigger console.warn
      } else {
        yield chunk;
      }
    } else {
      yield chunk;
    }
  }
})();
```

- [ ] **Step 2: Add step event handler to the stream wrapper**

Insert the import at line 1:
```javascript
import { setAgentStep, clearAgentStep } from "../lib/agentStep";
```

Add the step event handler as an `else if` before the final `else` clause (between the `thread_title` handler and the generic `yield chunk`):

```javascript
    } else if (
      chunk.event === "custom" &&
      chunk.data?.ns === "step"
    ) {
      const stepData = chunk.data.data;
      if (stepData) {
        setAgentStep(stepData);
      }
      // Don't yield — step events are consumed here, not rendered as messages
    } else {
      yield chunk;
    }
```

The complete modified section (lines 29-55):

```javascript
    return (async function* () {
      for await (const chunk of response) {
        if (
          chunk.event === "custom" &&
          chunk.data?.ns === "thread_title" &&
          externalId
        ) {
          const title = chunk.data.data?.title;
          if (title) {
            try {
              await client.threads.update(externalId, {
                metadata: { title },
              });
            } catch {
              // Best-effort — title should not block the conversation
            }
            // Don't yield — consumed here so it doesn't trigger console.warn
          } else {
            yield chunk;
          }
        } else if (
          chunk.event === "custom" &&
          chunk.data?.ns === "step"
        ) {
          const stepData = chunk.data.data;
          if (stepData) {
            setAgentStep(stepData);
          }
          // Don't yield — step events are consumed here, not rendered as messages
        } else {
          yield chunk;
        }
      }
    })();
```

---

### Task 5: Frontend — Create StepIndicator component

**Files:**
- Create: `frontend/src/components/Chat/StepIndicator.jsx`

- [ ] **Step 1: Create the component**

```jsx
import { useSyncExternalStore } from "react";
import { useAuiState } from "@assistant-ui/react";
import { getAgentStep, subscribeToAgentStep } from "../../lib/agentStep";

/**
 * Displays the current agent processing step while the model is running.
 *
 * Reads step events emitted by backend LangGraph nodes via the module-level
 * agentStep store. Shows a label like "Analyzing your query..." or
 * "Using: get_prediction" with animated dots.
 *
 * Replaces the simpler LoadingIndicator component — rendered in the same
 * position (fixed bottom-center pill).
 */
export default function StepIndicator() {
  const isRunning = useAuiState((s) => s.threads.main?.isRunning ?? false);
  const step = useSyncExternalStore(subscribeToAgentStep, getAgentStep);

  if (!isRunning) return null;

  const label = step?.label ?? null;
  const stepKey = step?.step ?? null;

  // Pick icon color based on step phase
  const dotColor =
    stepKey === "tool_selected" || stepKey === "running_tool"
      ? "bg-blue-400"
      : "bg-gray-400";

  return (
    <div
      className="pointer-events-none fixed bottom-16 left-1/2 flex -translate-x-1/2 items-center justify-center gap-2 rounded-full bg-white/80 px-4 py-2 shadow-sm"
      role="status"
      aria-label={label ?? "Agent is thinking"}
    >
      {/* Animated dots */}
      <span className="flex gap-1">
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:0ms]`}
        />
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:150ms]`}
        />
        <span
          className={`h-1.5 w-1.5 rounded-full ${dotColor} animate-bounce [animation-delay:300ms]`}
        />
      </span>

      {/* Step label */}
      {label && (
        <span className="text-xs font-medium text-gray-600 whitespace-nowrap">
          {label}
        </span>
      )}
    </div>
  );
}
```

---

### Task 6: Frontend — Wire StepIndicator into App.jsx

**Files:**
- Modify: `frontend/src/App.jsx:10` (change import)
- Modify: `frontend/src/App.jsx:89` (change rendered component)

- [ ] **Step 1: Replace `LoadingIndicator` import with `StepIndicator`**

Change line 10:
```jsx
import LoadingIndicator from "./components/Chat/LoadingIndicator";
```
To:
```jsx
import StepIndicator from "./components/Chat/StepIndicator";
```

- [ ] **Step 2: Replace the rendered instance**

Change line 89:
```jsx
          <LoadingIndicator />
```
To:
```jsx
          <StepIndicator />
```

- [ ] **Step 3: Verify frontend builds**

```bash
cd frontend
npm install 2>&1 | tail -3
npm run build 2>&1
```

Expected: Build succeeds with no errors. The old `LoadingIndicator` component is no longer imported — it's orphaned and can be deleted separately (not required for this plan).

---

### Task 7: Run full verification

- [ ] **Step 1: Run all backend tests**

```bash
cd backend
pytest tests/ -v 2>&1
```

Expected: All tests pass. Pay special attention to `test_graph.py` and `test_nodes.py`.

- [ ] **Step 2: Build frontend**

```bash
cd frontend
npm run build 2>&1
```

Expected: Build succeeds with no errors.

- [ ] **Step 3: Verify end-to-end flow (manual)**

1. Start LangGraph Server: `langgraph dev`
2. Start frontend: `npm run dev`
3. Open the app, upload a model, send a message like "What does the model predict for x=5.1?"
4. Observe the step indicator showing: "Analyzing your query..." → "Using: get_prediction" → "Running: get_prediction" → (disappears when response arrives)

---

### Cleanup (optional, not part of core plan)

The old `frontend/src/components/Chat/LoadingIndicator.jsx` is now orphaned. It can be deleted:

```bash
rm frontend/src/components/Chat/LoadingIndicator.jsx
```

This file is 21 lines and exclusively used in `App.jsx`. No other imports reference it.
