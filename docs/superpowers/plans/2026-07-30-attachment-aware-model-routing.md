# Attachment-Aware Model Routing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore normal text and tabular XAI tool execution while making a per-chat image attachment available either to direct image-XAI tools or to a vision-capable conversational LLM.

**Architecture:** Keep `selected_model_id` as the sole authority for XAI tool modality. The graph injects a thread attachment into tools only after routing selected an image model. Separately, the model-call node can enrich the latest human message with an OpenAI/LangChain image content block when a configuration flag confirms the conversational LLM supports vision; that enrichment never changes the selected XAI model.

**Tech Stack:** Python 3.10+, FastAPI, LangGraph, LangChain Core, langchain-ollama, langchain-openai, pytest.

## Global Constraints

- Do not import FastAPI, LangGraph, or LangChain from `src/xai/` or `src/conv/`.
- `selected_model_id` must be resolved per turn and injected before `ToolNode` execution; tool implementations must not use active-model state for automatic selection.
- A chat attachment is trusted only through `xai_thread_id` and `instance_store.get_for_thread()`; never accept an `instance_id` from browser tool arguments.
- `LLM_SUPPORTS_VISION` controls conversational image inspection only. It must never block direct image-XAI prediction or explanation.
- Preserve non-image requests and existing tool schemas. Do not add a new user-visible tool.
- Run backend tests from `backend/` so `src` is on `PYTHONPATH`.

---

## File Structure

- `backend/src/agent/model_routing.py`: removes the incorrect shared-tool image rejection while retaining explicit image-tool compatibility checks.
- `backend/src/agent/thread_context.py`: owns safe thread attachment lookup and conversion to a multimodal human message for vision-enabled LLM calls.
- `backend/src/agent/nodes.py`: augments the LLM input only when vision is configured and a current thread image exists; preserves OpenAI-compatible multimodal serialization.
- `backend/src/config/settings.py`: exposes the `LLM_SUPPORTS_VISION` setting.
- `backend/src/config/prompts.py`: gives the LLM unambiguous attachment and non-vision behavior rules.
- `backend/.env.example`: documents the explicit vision capability setting.
- `backend/tests/agent/test_model_routing_single_llm.py`: regression tests deterministic model resolution.
- `backend/tests/agent/test_thread_context.py`: tests attachment-to-message conversion and preserves tool injection isolation.
- `backend/tests/agent/test_nodes.py`: tests vision/non-vision model input construction and OpenAI-compatible content preservation.

### Task 1: Restore Cross-Modality Prediction Routing

**Files:**
- Modify: `backend/src/agent/model_routing.py:12-18,95-103`
- Modify: `backend/tests/agent/test_model_routing_single_llm.py`

**Interfaces:**
- Consumes: `resolve_model_for_state(state) -> dict[str, Any]` and the model catalog entries with `model_id` and `modality`.
- Produces: `routing_ok=True` and the requested tabular/text `selected_model_id` for shared tools such as `get_prediction` and `get_local_explanation`.

- [ ] **Step 1: Write failing routing regression tests**

```python
def test_tabular_prediction_is_not_rejected_as_image_tool(monkeypatch):
    catalog = [{"model_id": "diabetes-1", "name": "Diabetes", "modality": "tabular"}]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="diabetes-1"))

    result = model_routing.resolve_model_for_state(
        _state(tool_name="get_prediction", model_id="diabetes-1")
    )

    assert result["routing_ok"] is True
    assert result["selected_model_id"] == "diabetes-1"


def test_text_local_explanation_is_not_rejected_as_image_tool(monkeypatch):
    catalog = [{"model_id": "text-1", "name": "Text", "modality": "text"}]
    monkeypatch.setattr(model_routing, "build_runtime_model_catalog", lambda: catalog)
    monkeypatch.setattr(loader, "get_active", lambda: SimpleNamespace(model_id="text-1"))

    result = model_routing.resolve_model_for_state(
        _state(tool_name="get_local_explanation", model_id="text-1")
    )

    assert result["routing_ok"] is True
```

- [ ] **Step 2: Run the focused tests and confirm they fail**

Run: `pytest tests/agent/test_model_routing_single_llm.py -v`

Expected: the new tabular test fails with `routing_ok is False` and the reason identifies the tabular model as not image-compatible.

- [ ] **Step 3: Restrict unconditional image compatibility validation to image-only tools**

Replace the overloaded constant and compatibility condition with the following shape. Do not classify `get_prediction` or `get_local_explanation` as image-only: they dispatch by selected model modality.

```python
IMAGE_ONLY_TOOLS: set[str] = set()

# Keep this guard for any future tool whose contract can only accept image input.
incompatible = [
    call["name"]
    for call in calls
    if call["name"] in IMAGE_ONLY_TOOLS
    and selected.get("modality") not in {"image", "unknown"}
]
```

If the empty set is unnecessarily opaque after inspecting all registered tools, remove this compatibility block entirely and delete the constant. The selected model’s own tool implementation remains responsible for modality dispatch.

- [ ] **Step 4: Run routing tests and the graph regression suite**

Run: `pytest tests/agent/test_model_routing_single_llm.py tests/agent/test_graph.py -v`

Expected: PASS. In particular, the existing `run_tools` graph test still shows `model_used` for the selected Iris model.

- [ ] **Step 5: Commit the isolated routing repair**

```bash
git add backend/src/agent/model_routing.py backend/tests/agent/test_model_routing_single_llm.py
```

### Task 2: Add Configured Conversational Vision Input

**Files:**
- Modify: `backend/src/config/settings.py:5-21`
- Modify: `backend/src/agent/thread_context.py:1-72`
- Modify: `backend/src/agent/nodes.py:1-88,113-157`
- Modify: `backend/tests/agent/test_thread_context.py`
- Modify: `backend/tests/agent/test_nodes.py`

**Interfaces:**
- Consumes: `RunnableConfig` containing `configurable.xai_thread_id`; the thread-owned image returned by `instance_store.get_for_thread(thread_id)`.
- Produces: `with_thread_image_for_vision(messages: list[BaseMessage], config: RunnableConfig, enabled: bool) -> list[BaseMessage]`, which returns the original messages unless enabled and the current attachment is an image; otherwise replaces only the last `HumanMessage` with content blocks.
- Produces: `Settings.llm_supports_vision: bool`, loaded from `LLM_SUPPORTS_VISION` and defaulting to `False`.

- [ ] **Step 1: Write failing capability and attachment-message tests**

Add tests that create an `InstanceRecord` owned by `thread-id`, then assert the helper's exact behavior:

```python
def test_vision_helper_appends_thread_image_to_latest_human_message(monkeypatch, tmp_path):
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(b"image-bytes")
    monkeypatch.setattr(
        thread_context.instance_store,
        "get_for_thread",
        lambda thread_id: InstanceRecord(
            instance_id="image-1", instance_type="image", path=image_path,
            original_name="chart.png", mime_type="image/png", thread_id=thread_id,
        ),
    )
    messages = [SystemMessage(content="rules"), HumanMessage(content="What does this chart show?")]

    result = thread_context.with_thread_image_for_vision(
        messages, {"configurable": {"xai_thread_id": "thread-id"}}, enabled=True
    )

    assert result[0] is messages[0]
    assert result[-1].content[0] == {"type": "text", "text": "What does this chart show?"}
    assert result[-1].content[1]["type"] == "image_url"
    assert result[-1].content[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_vision_helper_leaves_messages_unchanged_when_disabled(monkeypatch):
    messages = [HumanMessage(content="Read the screenshot")]
    assert thread_context.with_thread_image_for_vision(messages, {}, enabled=False) is messages
```

Add a node-level OpenAI serialization test:

```python
def test_serialize_openai_message_preserves_multimodal_content():
    message = HumanMessage(content=[
        {"type": "text", "text": "Read this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
    ])

    assert _serialize_message_for_openai(message)["content"] == message.content
```

- [ ] **Step 2: Run the focused tests and confirm they fail**

Run: `pytest tests/agent/test_thread_context.py tests/agent/test_nodes.py -v`

Expected: FAIL because `with_thread_image_for_vision` and the capability field do not exist; the serializer converts content blocks to text.

- [ ] **Step 3: Add the explicit capability setting**

In `Settings`, add a boolean field with its environment alias:

```python
llm_supports_vision: bool = Field(
    default=False,
    validation_alias="LLM_SUPPORTS_VISION",
)
```

Do not infer vision support from provider or model name. A deployment owner must opt in after selecting a model that supports image content and tool calling.

- [ ] **Step 4: Implement the safe multimodal attachment helper**

In `thread_context.py`, add imports for `base64`, `BaseMessage`, and `HumanMessage`. Implement the helper with this behavior:

```python
def with_thread_image_for_vision(
    messages: list[BaseMessage], config: RunnableConfig, enabled: bool
) -> list[BaseMessage]:
    if not enabled:
        return messages
    instance_id = get_active_image_instance_id(config)
    if instance_id is None:
        return messages
    record = instance_store.get(instance_id)
    if record is None or record.instance_type != "image":
        return messages
    last_human_index = next(
        (index for index in range(len(messages) - 1, -1, -1)
        if isinstance(messages[index], HumanMessage)),
        None,
    )
    if last_human_index is None:
        return messages
    encoded = base64.b64encode(record.path.read_bytes()).decode("ascii")
    content = [
        {"type": "text", "text": message_content_to_text(messages[last_human_index].content)},
        {"type": "image_url", "image_url": {"url": f"data:{record.mime_type};base64,{encoded}"}},
    ]
    enriched = messages[last_human_index].model_copy(update={"content": content})
    return [*messages[:last_human_index], enriched, *messages[last_human_index + 1:]]
```

Use the actual existing `instance_store` lookup API after inspecting it. Catch `OSError` around `read_bytes()` and return the unmodified messages so a deleted attachment does not fail an unrelated chat turn. Import `message_content_to_text` from `src.agent.message_utils` rather than duplicating text normalization.

- [ ] **Step 5: Call the helper only for the conversational model input and preserve content blocks for OpenAI-compatible providers**

Update `call_model()` after it builds `messages`:

```python
messages = with_thread_image_for_vision(
    messages, config, enabled=settings.llm_supports_vision
)
```

Update `_serialize_message_for_openai()` so list-based `message.content` is sent unchanged:

```python
content = message.content if isinstance(message.content, list) else message_content_to_text(message.content)
serialized = {"role": role, "content": content}
```

The Ollama branch already receives LangChain messages directly; do not add provider-specific base64 logic there.

- [ ] **Step 6: Run focused tests, then the complete backend suite**

Run: `pytest tests/agent/test_thread_context.py tests/agent/test_nodes.py -v`

Expected: PASS.

Run: `pytest -q`

Expected: PASS. If optional XAI dependencies are unavailable, record the pre-existing skipped tests separately; do not weaken assertions.

- [ ] **Step 7: Commit the conversational vision boundary**

```bash
git add backend/src/config/settings.py backend/src/agent/thread_context.py backend/src/agent/nodes.py backend/tests/agent/test_thread_context.py backend/tests/agent/test_nodes.py
```

### Task 3: Make Attachment Intent and Non-Vision Behavior Explicit

**Files:**
- Modify: `backend/src/config/prompts.py:10-35`
- Modify: `backend/.env.example:1-5`
- Modify: `backend/tests/agent/test_nodes.py`

**Interfaces:**
- Consumes: the attachment capability injected by Task 2 and `settings.llm_supports_vision`.
- Produces: prompt rules that distinguish explicit image-XAI requests, supporting attachments, ambiguous attachments, and non-vision limitations without adding a tool or changing tool arguments.

- [ ] **Step 1: Write failing prompt-content tests**

```python
def test_system_prompt_separates_image_xai_from_attachment_context():
    prompt = build_system_prompt([])

    assert "only when the user explicitly asks to predict, classify, or explain the attached image" in prompt
    assert "Do not select an image XAI model solely because an attachment exists" in prompt
    assert "cannot inspect a supporting attachment" in prompt
```

- [ ] **Step 2: Run the focused test and confirm it fails**

Run: `pytest tests/agent/test_nodes.py -v`

Expected: FAIL because the current prompt only tells the LLM to use `instance: {}` for image-model requests.

- [ ] **Step 3: Add concise attachment-routing instructions to the system prompt**

Add rules equivalent to the following, keeping existing image-tool instructions intact:

```text
- A chat image attachment is not automatically an image-XAI request. Select an image model only when the user explicitly asks to predict, classify, or explain that attached image.
- For an explicit image-XAI request, select the compatible image model and call the relevant tool with instance: {}. This works even when you cannot visually inspect the attachment.
- When an attachment is supporting context (for example a screenshot or chart), do not select an image XAI model just because it exists. If visual content is available to you, interpret it as context; otherwise state that you cannot inspect the attachment and ask for the relevant text or details.
- If it is unclear whether the user wants image-XAI or help interpreting the attachment, ask one short clarification.
```

Do not expose `LLM_SUPPORTS_VISION` or implementation details to users; phrase the limitation as a capability statement.

- [ ] **Step 4: Document the deployment opt-in**

Append to `backend/.env.example`:

```dotenv
# Set true only when AGENT_MODEL accepts image content and supports tool calls.
LLM_SUPPORTS_VISION=false
```

- [ ] **Step 5: Run prompt, agent, routing, and full tests**

Run: `pytest tests/agent/test_nodes.py tests/agent/test_model_routing_single_llm.py tests/agent/test_thread_context.py -v`

Expected: PASS.

Run: `pytest -q`

Expected: PASS.

- [ ] **Step 6: Commit prompt and configuration documentation**

```bash
git add backend/src/config/prompts.py backend/.env.example backend/tests/agent/test_nodes.py
```

## Final Verification

- [ ] Run `pytest -q` from `backend/` and record the result.
- [ ] Manually verify a tabular prediction with no attachment: it reaches `get_prediction`, returns a real result, and does not show `{"cancelled": true}`.
- [ ] Manually verify an explicit attached-image prediction with `LLM_SUPPORTS_VISION=false`: it selects the image model and executes directly.
- [ ] Manually verify a supporting screenshot request with `LLM_SUPPORTS_VISION=false`: it asks for textual details and does not call an image XAI tool.
- [ ] With a model that supports images and tool calls, set `LLM_SUPPORTS_VISION=true` and verify a screenshot request reaches the LLM as image content but does not automatically invoke an image XAI tool.
