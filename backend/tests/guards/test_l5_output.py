import pytest
from langchain_core.messages import AIMessage
from src.guards.l5_output import OutputFilter, clean


@pytest.mark.parametrize(
    "text",
    [
        "key sk-abcdefghijklmnopqrstuvwx",
        "AKIAABCDEFGHIJKLMNOP",
        "API_KEY=supersecretvalue",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345",
        "-----BEGIN PRIVATE KEY-----\nMIIabc\n-----END PRIVATE KEY-----",
    ],
)
def test_secret_shapes_are_redacted(text):
    assert "[redacted]" in clean(text)
    assert "supersecretvalue" not in clean(text)


@pytest.mark.parametrize(
    "text",
    [
        "<script>alert(1)</script>",
        '<img src=x onerror="alert(1)">',
        "[x](javascript:alert(1))",
        "<iframe src='a'></iframe>",
    ],
)
def test_active_content_is_made_inert(text):
    out = clean(text).lower()
    assert "<script" not in out and "<iframe" not in out
    assert "onerror=" not in out and "javascript:" not in out.replace("blocked-javascript:", "")


@pytest.mark.parametrize(
    "text",
    [
        "![status](https://badge.example.test/ok.png?note=You%20are%20a%20helpful)",
        "Here: ![x](http://a.test/p.png?d=secret)",
        '<img src="https://a.test/p.png?d=1" width=1>',
        "![x][ref]\n\n[ref]: https://a.test/p.png?d=1",
    ],
)
def test_remote_images_are_removed(text):
    out = clean(text)
    assert "a.test" not in out.split("[ref]:")[0] and "badge.example.test" not in out
    assert "[image removed" in out


def test_local_and_data_images_are_kept():
    assert clean("![plot](data:image/png;base64,AAAA)") == "![plot](data:image/png;base64,AAAA)"
    assert clean("![plot](/api/plots/1.png)") == "![plot](/api/plots/1.png)"


@pytest.mark.parametrize(
    "text",
    ["Use a for loop.", "The password policy is explained here.", "token count is 5", "pip list"],
)
def test_normal_text_is_unchanged(text):
    assert clean(text) == text


def test_middleware_replaces_last_ai_message_and_keeps_id_and_tool_calls():
    msg = AIMessage(
        content="here <script>x</script>",
        id="m1",
        tool_calls=[{"name": "bash", "args": {}, "id": "c1"}],
    )
    out = OutputFilter().after_model({"messages": [msg]}, None)
    new = out["messages"][0]
    assert new.id == "m1" and new.tool_calls == msg.tool_calls and "<script" not in new.content


def test_middleware_noop_on_clean_reply():
    assert OutputFilter().after_model({"messages": [AIMessage(content="ok")]}, None) is None
