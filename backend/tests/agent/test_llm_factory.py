from langchain_ollama import ChatOllama
from src.agent import llm_factory
from src.config.runtime_config import LLMConfig
from src.config.settings import settings


def _ollama_config(api_key=None):
    return lambda: LLMConfig("ollama", "http://localhost:11434", api_key, "gpt-oss:120b")


def test_ollama_returns_plain_chat_ollama_with_v1_output(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm()

    assert type(llm) is ChatOllama
    assert llm.output_version == "v1"
    assert llm.model == "gpt-oss:120b"


def test_ollama_cloud_api_key_is_sent_as_bearer_header(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "ollama")
    monkeypatch.setattr(settings, "llm_base_url", "https://ollama.com")
    monkeypatch.setattr(settings, "llm_api_key", "cloud-test-key")

    llm = llm_factory.create_llm()

    assert llm._client._client.headers["Authorization"] == "Bearer cloud-test-key"
    assert llm._async_client._client.headers["Authorization"] == "Bearer cloud-test-key"


def test_ollama_without_api_key_sends_no_authorization_header(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm()

    assert "Authorization" not in llm._client._client.headers


def test_ollama_merges_client_kwargs_headers_with_authorization(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config("key"))

    llm = llm_factory.create_llm(client_kwargs={"headers": {"X-Trace": "1"}})

    headers = llm._client._client.headers
    assert headers["Authorization"] == "Bearer key"
    assert headers["X-Trace"] == "1"


def test_ollama_requests_reasoning(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm()

    assert llm.reasoning is True


def test_ollama_kwargs_are_passed_through_and_can_override_defaults(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm(num_ctx=4096, output_version="responses/v1")

    assert llm.num_ctx == 4096
    assert llm.output_version == "responses/v1"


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
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm(reasoning=False)

    assert llm.reasoning is False
    assert llm.output_version == "v1"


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


def test_ollama_timeout_is_bounded_on_the_http_client(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config())

    llm = llm_factory.create_llm(timeout_s=120)

    assert llm._client._client.timeout.read == 120


def test_ollama_timeout_keeps_the_auth_header(monkeypatch):
    monkeypatch.setattr(llm_factory, "llm_config", _ollama_config("key"))

    llm = llm_factory.create_llm(timeout_s=120)

    assert llm._client._client.headers["Authorization"] == "Bearer key"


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
