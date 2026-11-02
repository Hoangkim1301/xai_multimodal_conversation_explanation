from src.api.routes import title
from src.config.runtime_config import LLMConfig


def test_title_client_uses_placeholder_for_openai_compatible_without_key(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(title, "ChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        title,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    title._create_llm()

    assert captured["api_key"] == "not-needed"
    assert captured["base_url"] == "http://gpu-host:8000/v1"
