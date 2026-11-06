from src.agent import llm_factory
from src.config.runtime_config import LLMConfig
from src.config.settings import settings


def test_ollama_cloud_api_key_is_sent_as_bearer_header(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ReasoningChatOllama", FakeChatOllama)
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_base_url", "https://ollama.com")
    monkeypatch.setattr(settings, "llm_api_key", "cloud-test-key")

    llm_factory.create_llm()

    assert captured["client_kwargs"]["headers"] == {"Authorization": "Bearer cloud-test-key"}


def test_ollama_requests_reasoning(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ReasoningChatOllama", FakeChatOllama)
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("ollama", "http://localhost:11434", None, "gpt-oss:120b"),
    )

    llm_factory.create_llm()

    assert captured["reasoning"] is True


def test_openai_compatible_without_key_uses_placeholder(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ReasoningChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    llm_factory.create_llm()

    assert captured["api_key"] == "not-needed"
    assert captured["base_url"] == "http://gpu-host:8000/v1"
    assert captured["model"] == "served-model"


def test_reasoning_off_for_ollama(monkeypatch):
    captured = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ReasoningChatOllama", FakeChatOllama)
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("ollama", "http://localhost:11434", None, "gpt-oss:120b"),
    )

    llm_factory.create_llm(reasoning=False)

    assert captured["reasoning"] is False


def test_reasoning_off_for_openai_compatible_uses_lowest_effort(monkeypatch):
    captured = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(llm_factory, "ReasoningChatOpenAI", FakeChatOpenAI)
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    llm_factory.create_llm(reasoning=False)

    assert captured["reasoning_effort"] == "low"
