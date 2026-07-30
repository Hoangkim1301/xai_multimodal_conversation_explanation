# Attachment-Aware Model Routing Manual Test Cases

## Purpose

Verify that chat image attachments do not override normal model routing, while
explicit image-XAI requests still run against an appropriate image model.

Run these cases after changes to model routing, chat attachments, LLM provider
configuration, tool execution, or the image composer.

## Preconditions

- The backend, LangGraph server, and frontend are running.
- At least one tabular model and one image classifier are registered.
- The tabular model has known feature names and accepts a valid example.
- A valid image is available for the image classifier.
- Use a new chat for each case unless the case says otherwise.
- Expand the tool-call details after each run and record the `model_used` value.

## Case 1: Normal Tabular Prediction

**Purpose:** Ensure a normal prediction is not classified as image-only.

1. Do not attach an image.
2. Send a valid tabular prediction request with all required feature values.
3. Wait for the response.

**Expected:**

- `get_prediction` executes.
- The intended tabular model appears in `model_used`.
- A real predicted label/value is displayed.
- No tool result contains `{"cancelled": true}`.
- No response says the tabular model is not an image model.

## Case 2: Tabular Prediction With Unrelated Attachment

**Purpose:** Ensure attachment presence does not change a clearly tabular request.

1. Attach any unrelated image, such as a screenshot.
2. Send a valid tabular prediction request with all required feature values in text.
3. Wait for the response.

**Expected:**

- `get_prediction` executes against the intended tabular model.
- The attached image is not passed to the tabular prediction tool.
- The result matches the behavior from Case 1 for the same feature values.
- The agent does not select an image XAI model solely because an image is attached.

## Case 3: Explicit Image-XAI Prediction Without Conversational Vision

**Purpose:** Ensure direct image-XAI works even when the LLM cannot inspect images.

1. Set `LLM_SUPPORTS_VISION=false` and restart the backend and LangGraph server.
2. Attach an image compatible with a registered image classifier.
3. Ask explicitly to predict, classify, or explain the attached image.
4. Wait for the response.

**Expected:**

- A compatible image model is selected.
- The appropriate image XAI tool executes using the thread attachment.
- `model_used.modality` is `image`.
- The agent does not ask the user to describe the image before executing XAI.
- The agent does not expose or request an `instance_id`.

## Case 4: Supporting Attachment Without Conversational Vision

**Purpose:** Ensure a non-vision LLM does not pretend to read screenshots.

1. Set `LLM_SUPPORTS_VISION=false`.
2. Attach a screenshot, chart, or other supporting image.
3. Ask what the screenshot/chart shows without requesting an image-model prediction or explanation.
4. Wait for the response.

**Expected:**

- The agent says it cannot inspect the supporting attachment.
- The agent asks for relevant text or details.
- No image XAI tool is called.
- No image model is selected simply because an attachment exists.

## Case 5: Ambiguous Attachment Intent

**Purpose:** Ensure ambiguous image attachments trigger clarification rather than unsafe routing.

1. Attach an image.
2. Send an ambiguous request, such as "Help with this."
3. Wait for the response.

**Expected:**

- The agent asks whether the user wants image-model prediction/explanation or help interpreting the attachment.
- No XAI tool runs before the user clarifies intent.
- No cancelled tool-call result is shown.

## Case 6: Supporting Attachment With Conversational Vision

**Purpose:** Ensure vision-enabled LLMs receive screenshots as context without forcing image-XAI routing.

1. Use an LLM that supports both image input and tool calling.
2. Set `LLM_SUPPORTS_VISION=true` and restart the backend and LangGraph server.
3. Attach a readable screenshot containing valid tabular feature values or model-relevant context.
4. Ask for a tabular prediction or ask a question that requires interpreting the screenshot.
5. Wait for the response.

**Expected:**

- The LLM can use the screenshot as conversational context.
- If it calls an XAI tool, the selected model matches the user request and screenshot content.
- A screenshot containing tabular features does not automatically select an image XAI model.
- If feature values are incomplete or unclear, the agent asks only for the missing details.

## Case 7: Attachment Lifecycle Isolation

**Purpose:** Ensure image attachments belong only to their chat thread.

1. In Chat A, attach an image.
2. Create Chat B without an attachment.
3. In Chat B, explicitly ask to predict an image.
4. Return to Chat A and explicitly ask to predict the attached image.

**Expected:**

- Chat B asks for an image attachment and never uses Chat A's image.
- Chat A uses only its own attachment.
- Deleting Chat A's attachment prevents later image-XAI execution in Chat A until another image is attached.

## Regression Record

For each run, record:

| Date | Build/Commit | Case | LLM Provider/Model | `LLM_SUPPORTS_VISION` | Result | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | | Pass / Fail | |

When a case fails, capture the user request, selected `model_used`, tool result,
and the graph server logs for the same thread.
