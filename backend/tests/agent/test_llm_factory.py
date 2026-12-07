from src.agent import llm_factory
from src.config.runtime_config import LLMConfig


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


def test_openai_compatible_timeout_is_passed_to_the_client(monkeypatch):
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    llm = llm_factory.create_llm(timeout_s=120)

    assert llm.request_timeout == 120


def test_chat_clients_get_no_request_timeout_by_default(monkeypatch):
    monkeypatch.setattr(
        llm_factory,
        "llm_config",
        lambda: LLMConfig("openai-compatible", "http://gpu-host:8000/v1", None, "served-model"),
    )

    llm = llm_factory.create_llm()

    assert llm.request_timeout is None
