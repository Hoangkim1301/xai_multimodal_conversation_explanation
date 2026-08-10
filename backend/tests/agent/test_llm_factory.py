from src.agent import llm_factory


def test_ollama_cloud_api_key_is_sent_as_bearer_header(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ChatOllama", FakeChatOllama)
    monkeypatch.setattr(llm_factory.settings, "llm_provider", "ollama")
    monkeypatch.setattr(llm_factory.settings, "llm_base_url", "https://ollama.com")
    monkeypatch.setattr(llm_factory.settings, "llm_api_key", "cloud-test-key")

    llm_factory.create_llm()

    assert captured["client_kwargs"]["headers"] == {
        "Authorization": "Bearer cloud-test-key"
    }
