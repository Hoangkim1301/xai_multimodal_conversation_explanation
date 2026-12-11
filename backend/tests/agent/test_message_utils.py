from langchain_core.messages import AIMessage
from src.agent.message_utils import message_content_to_text


def test_message_content_to_text_ignores_reasoning_parts():
    content = [
        {"type": "thinking", "thinking": "Hidden reasoning"},
        {"type": "text", "text": "Visible answer"},
    ]

    flattened = message_content_to_text(content)

    assert flattened == "Visible answer"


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
