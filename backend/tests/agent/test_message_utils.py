from langchain_core.messages import AIMessage
from src.agent.message_utils import (
    add_llm_name_metadata,
    message_content_to_text,
    normalize_ai_message_content,
)


def test_add_llm_name_metadata_preserves_existing_metadata():
    message = AIMessage(
        content="Answer",
        additional_kwargs={"metadata": {"source": "test"}, "provider_key": "value"},
    )

    updated = add_llm_name_metadata(message, "gpt-oss:120b")

    assert updated.additional_kwargs == {
        "metadata": {"source": "test", "llm_name": "gpt-oss:120b"},
        "provider_key": "value",
    }
    assert message.additional_kwargs == {
        "metadata": {"source": "test"},
        "provider_key": "value",
    }


def test_normalize_ai_message_content_leaves_plain_text_unchanged():
    message = AIMessage(content="Plain answer")

    normalized = normalize_ai_message_content(message)

    assert normalized.content == "Plain answer"


def test_normalize_ai_message_content_keeps_reasoning_and_text_parts():
    message = AIMessage(
        content=[
            {"type": "reasoning", "summary": [{"text": "Check the features"}]},
            {"type": "text", "text": "The model predicts class A."},
        ],
    )

    normalized = normalize_ai_message_content(message)

    assert normalized.content == [
        {"type": "thinking", "thinking": "Check the features"},
        {"type": "text", "text": "The model predicts class A."},
    ]


def test_normalize_ai_message_content_splits_think_tags_from_text():
    message = AIMessage(content="<think>Compare the top features</think>Prediction stays positive.")

    normalized = normalize_ai_message_content(message)

    assert normalized.content == [
        {"type": "thinking", "thinking": "Compare the top features"},
        {"type": "text", "text": "Prediction stays positive."},
    ]


def test_normalize_ai_message_content_ignores_empty_reasoning_payloads():
    message = AIMessage(content="Answer", additional_kwargs={"reasoning": []})

    normalized = normalize_ai_message_content(message)

    assert normalized.content == "Answer"


def test_message_content_to_text_ignores_reasoning_parts():
    content = [
        {"type": "thinking", "thinking": "Hidden reasoning"},
        {"type": "text", "text": "Visible answer"},
    ]

    flattened = message_content_to_text(content)

    assert flattened == "Visible answer"


def test_normalize_keeps_one_thinking_block_for_streamed_message():  # Review focus 5
    from langchain_core.messages import AIMessage
    from src.agent.llm.reasoning import text_block, thinking_block
    from src.agent.message_utils import message_content_to_text, normalize_ai_message_content

    message = AIMessage(content=[thinking_block("Plan done."), text_block("51")])

    normalized = normalize_ai_message_content(message)

    assert normalized.content == [
        {"type": "thinking", "thinking": "Plan done."},
        {"type": "text", "text": "51"},
    ]
    assert message_content_to_text(normalized.content) == "51"


def test_without_image_payloads_replaces_base64_fields_and_keeps_the_stored_message():
    import json

    from langchain_core.messages import ToolMessage
    from src.agent.message_utils import IMAGE_PAYLOAD_NOTICE, without_image_payloads

    original = ToolMessage(
        content=json.dumps(
            {"predicted_label": "dress", "overlay_b64": "A" * 5000, "top_regions": [{"x": 1}]}
        ),
        tool_call_id="call-1",
    )

    cleaned = without_image_payloads([original])[0]

    payload = json.loads(cleaned.content)
    assert payload["overlay_b64"] == IMAGE_PAYLOAD_NOTICE
    assert payload["predicted_label"] == "dress"
    assert payload["top_regions"] == [{"x": 1}]
    assert "A" * 100 in original.content


def test_without_image_payloads_strips_ui_human_image_urls_but_keeps_data_uris():
    from langchain_core.messages import HumanMessage
    from src.agent.message_utils import without_image_payloads

    ui_only = HumanMessage(
        content=[
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "/api/instances/abc/image"}},
        ]
    )
    data_uri = HumanMessage(
        content=[
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ]
    )

    cleaned_ui, cleaned_data = without_image_payloads([ui_only, data_uri])

    assert cleaned_ui.content == "What is this?"
    assert cleaned_data.content == data_uri.content


def test_without_image_payloads_uses_a_visible_placeholder_for_image_only_messages():
    from langchain_core.messages import HumanMessage
    from src.agent.message_utils import without_image_payloads

    image_only = HumanMessage(
        content=[{"type": "image_url", "image_url": {"url": "/api/instances/abc/image"}}]
    )

    (cleaned,) = without_image_payloads([image_only])

    assert cleaned.content == "[image]"
