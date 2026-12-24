import json

import httpx
import pytest
from fastapi.testclient import TestClient
from src.api.app import app
from src.api.routes import setup as setup_routes
from src.config import runtime_config
from src.config.runtime_config import LLMConfig, saved_config
from src.config.settings import settings


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "simxai_data_dir", str(tmp_path))
    monkeypatch.setattr(runtime_config, "_explicit_settings_fields", lambda: set())
    monkeypatch.setattr(settings, "llm_api_key", None)
    monkeypatch.setattr(settings, "agent_model", "qwen-3.5-9b")
    monkeypatch.setattr(settings, "llm_provider", "openai-compatible")
    monkeypatch.setattr(settings, "llm_base_url", "http://localhost:11434")
    return TestClient(app)


def _probe_ok(config, transport=None, check_model=True):
    return setup_routes.ProbeResult(reachable=True, model_listed=True, message="Connected.")


def _probe_down(config, transport=None, check_model=True):
    return setup_routes.ProbeResult(reachable=False, message="Could not reach endpoint.")


def test_status_is_unconfigured_on_first_run(client):
    body = client.get("/setup/status").json()

    assert body["configured"] is False
    assert body["source"] == "none"
    assert body["persistent"] is True
    assert body["api_key_set"] is False


def test_save_writes_config_and_status_reports_it_without_the_key(client, monkeypatch, tmp_path):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)

    response = client.post(
        "/setup/llm",
        json={
            "provider": "openai",
            "base_url": "http://gpu-host:8000/v1/",
            "agent_model": " served-model ",
            "api_key": "top-secret",
        },
    )

    assert response.status_code == 200
    assert response.json()["saved"] is True
    assert (tmp_path / "simxai.json").exists()

    status_response = client.get("/setup/status")
    status = status_response.json()
    assert status["configured"] is True
    assert status["source"] == "saved"
    assert status["provider"] == "openai-compatible"
    assert status["base_url"] == "http://gpu-host:8000/v1"
    assert status["agent_model"] == "served-model"
    assert status["api_key_set"] is True
    assert "top-secret" not in response.text
    assert "top-secret" not in status_response.text


def test_blank_api_key_keeps_the_saved_key(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)
    base = {"provider": "openai-compatible", "base_url": "http://gpu-host:8000/v1"}
    client.post("/setup/llm", json={**base, "agent_model": "m", "api_key": "kept-key"})

    client.post("/setup/llm", json={**base, "agent_model": "m2", "api_key": ""})

    assert saved_config().api_key == "kept-key"
    assert saved_config().agent_model == "m2"


def test_unreachable_endpoint_is_rejected_and_nothing_is_saved(client, monkeypatch, tmp_path):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_down)

    response = client.post(
        "/setup/llm",
        json={"provider": "openai-compatible", "base_url": "http://nope", "agent_model": "m"},
    )

    assert response.status_code == 400
    assert response.json()["detail"]["message"] == "Could not reach endpoint."
    assert not (tmp_path / "simxai.json").exists()


def test_skip_check_saves_even_when_endpoint_is_unreachable(client, monkeypatch, tmp_path):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_down)

    response = client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "http://llm-host:8000/v1",
            "agent_model": "m",
            "skip_check": True,
        },
    )

    assert response.status_code == 200
    assert (tmp_path / "simxai.json").exists()


@pytest.mark.parametrize(
    "payload",
    [
        {"provider": "anthropic", "base_url": "http://x", "agent_model": "m"},
        {"provider": "openai-compatible", "base_url": "ftp://x", "agent_model": "m"},
    ],
)
def test_invalid_input_is_rejected(client, monkeypatch, payload):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)

    response = client.post("/setup/llm", json=payload)

    assert response.status_code == 422


def test_save_without_data_dir_is_a_server_error(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)
    monkeypatch.setattr(settings, "simxai_data_dir", "")

    response = client.post(
        "/setup/llm",
        json={"provider": "openai-compatible", "base_url": "http://x", "agent_model": "m"},
    )

    assert response.status_code == 500
    assert "SIMXAI_DATA_DIR" in response.json()["detail"]


def test_probe_reports_model_found_for_openai_compatible():
    def handler(request):
        assert request.url.path == "/v1/models"
        assert request.headers["authorization"] == "Bearer k"
        return httpx.Response(200, json={"data": [{"id": "served-model"}]})

    config = LLMConfig("openai-compatible", "http://h:8000/v1", "k", "served-model")
    result = setup_routes.probe_llm_endpoint(config, transport=httpx.MockTransport(handler))

    assert result.reachable is True
    assert result.model_listed is True


def test_probe_warns_when_model_is_not_listed():
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "other"}]})

    config = LLMConfig("openai-compatible", "https://llm.example.com/v1", None, "llama3.1")
    result = setup_routes.probe_llm_endpoint(config, transport=httpx.MockTransport(handler))

    assert result.reachable is True
    assert result.model_listed is False


def test_probe_explains_bad_key():
    def handler(request):
        return httpx.Response(401, json={"error": "unauthorized"})

    config = LLMConfig("openai-compatible", "https://llm.example.com/v1", "bad", "m")
    result = setup_routes.probe_llm_endpoint(config, transport=httpx.MockTransport(handler))

    assert result.reachable is False
    assert "rejected the API key" in result.message


def test_probe_explains_hints_at_v1_suffix_on_404():
    def handler(request):
        return httpx.Response(404)

    config = LLMConfig("openai-compatible", "http://h:8000/v1", None, "m")
    result = setup_routes.probe_llm_endpoint(config, transport=httpx.MockTransport(handler))

    assert result.reachable is False
    assert "usually end in /v1" in result.message


def test_probe_reports_connection_failure():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    config = LLMConfig("openai-compatible", "http://127.0.0.1:9/v1", None, "m")
    result = setup_routes.probe_llm_endpoint(config, transport=httpx.MockTransport(handler))

    assert result.reachable is False
    assert "Could not reach" in result.message


def test_openai_compatible_saves_without_a_key(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)

    response = client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "http://gpu-host:8000/v1",
            "agent_model": "served-model",
        },
    )

    assert response.status_code == 200
    status = client.get("/setup/status").json()
    assert status["configured"] is True
    assert status["api_key_set"] is False


def test_new_address_never_receives_the_saved_key(client, monkeypatch):
    sent_keys = []

    def probe(config, transport=None, check_model=True):
        sent_keys.append(config.api_key)
        return _probe_ok(config)

    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", probe)
    client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "https://llm.example.com/v1",
            "agent_model": "m",
            "api_key": "cloud-key",
        },
    )

    client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "http://gpu-host:8000/v1",
            "agent_model": "m",
            "api_key": "",
        },
    )

    assert sent_keys == ["cloud-key", None]
    assert saved_config().api_key is None


def test_blank_model_keeps_the_saved_model(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)
    base = {"provider": "openai-compatible", "base_url": "http://gpu-host:8000/v1"}

    client.post("/setup/llm", json={**base, "agent_model": "kept-model"})
    client.post("/setup/llm", json={**base, "base_url": "http://other:8000/v1"})

    assert saved_config().agent_model == "kept-model"
    assert saved_config().base_url == "http://other:8000/v1"


def test_first_save_without_model_falls_back_to_the_configured_default(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)

    response = client.post(
        "/setup/llm", json={"provider": "openai-compatible", "base_url": "http://x:8000/v1"}
    )

    assert response.status_code == 200
    assert saved_config().agent_model == "qwen-3.5-9b"


def test_models_route_lists_the_names_the_server_reports(client, monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, headers=None):
            assert url.endswith("/models")
            return httpx.Response(
                200,
                json={"data": [{"id": "b-model"}, {"id": "a-model"}]},
                request=httpx.Request("GET", url),
            )

    monkeypatch.setattr(setup_routes.httpx, "AsyncClient", FakeClient)

    body = client.get("/setup/models").json()

    assert body["models"] == ["a-model", "b-model"]
    assert body["default"] == "qwen-3.5-9b"


def test_models_route_returns_an_empty_list_when_the_server_is_down(client, monkeypatch):
    class DownClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def get(self, url, headers=None):
            raise httpx.ConnectError("down")

    monkeypatch.setattr(setup_routes.httpx, "AsyncClient", DownClient)

    body = client.get("/setup/models").json()

    assert body["models"] == []
    assert "ConnectError" in body["message"]


def test_check_lists_models_without_saving(client, monkeypatch, tmp_path):
    seen = {}

    def probe(config, transport=None, check_model=True):
        seen["key"] = config.api_key
        return setup_routes.ProbeResult(reachable=True, message="Connected.", models=["a", "b"])

    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", probe)

    body = client.post(
        "/setup/check",
        json={"provider": "openai-compatible", "base_url": "http://x:8000/v1", "api_key": "k"},
    ).json()

    assert body["models"] == ["a", "b"]
    assert seen["key"] == "k"
    assert not (tmp_path / "simxai.json").exists()


@pytest.mark.parametrize(
    "base_url, expected_key",
    [("http://gpu-host:8000/v1/", "saved-key"), ("http://other-host:8000/v1", None)],
)
def test_check_reuses_the_saved_key_only_for_the_saved_address(
    client, monkeypatch, base_url, expected_key
):
    seen = {}

    def probe(config, transport=None, check_model=True):
        seen["key"] = config.api_key
        return setup_routes.ProbeResult(reachable=True, message="Connected.")

    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)
    client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "http://gpu-host:8000/v1",
            "agent_model": "m",
            "api_key": "saved-key",
        },
    )
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", probe)

    client.post("/setup/check", json={"provider": "openai-compatible", "base_url": base_url})

    assert seen["key"] == expected_key


def test_probe_returns_the_sorted_model_names():
    def handler(request):
        return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})

    config = LLMConfig("openai-compatible", "http://h:8000/v1", None, "")
    result = setup_routes.probe_llm_endpoint(
        config, transport=httpx.MockTransport(handler), check_model=False
    )

    assert result.models == ["a", "b"]


def test_health_reports_the_model_saved_in_setup(client, monkeypatch):
    monkeypatch.setattr(setup_routes, "probe_llm_endpoint", _probe_ok)
    client.post(
        "/setup/llm",
        json={
            "provider": "openai-compatible",
            "base_url": "http://gpu-host:8000/v1",
            "agent_model": "chosen-model",
        },
    )

    assert client.get("/health").json()["llm_name"] == "chosen-model"


def test_preferences_override_the_environment_and_keep_other_values(client, monkeypatch):
    monkeypatch.setattr(settings, "llm_vision", None)
    monkeypatch.setattr(settings, "llm_context_window", 256_000)
    start = client.get("/setup/preferences").json()
    assert start == {"llm_vision": True, "llm_context_window": 256_000, "thinking_enabled": True}

    client.post("/setup/preferences", json={"llm_vision": False})
    body = client.post("/setup/preferences", json={"llm_context_window": "32k"}).json()

    assert body == {"llm_vision": False, "llm_context_window": 32_000, "thinking_enabled": True}
    assert client.get("/health").json()["context_window"] == 32_000


@pytest.mark.parametrize("value", ["", "abc", "0", "-5", "infk"])
def test_preferences_reject_a_bad_context_window(client, value):
    response = client.post("/setup/preferences", json={"llm_context_window": value})

    assert response.status_code == 422
    assert runtime_config.saved_app_settings() == {}


def test_features_are_saved_and_the_agent_is_restarted(client, monkeypatch):
    calls = []
    monkeypatch.setattr(settings, "simxai_agent_restart_cmd", "restart agent")
    monkeypatch.setattr(setup_routes.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    monkeypatch.setattr(settings, "rag_database_url", "")
    wanted = {
        "genui_enabled": True,
        "genui_widgets_enabled": False,
        "memory_enabled": True,
        "subagents_enabled": False,
    }

    response = client.post("/setup/features", json=wanted)

    assert response.json() == {
        **wanted,
        "mcp_enabled": False,
        "mcp_servers": [],
        "rag_enabled": False,
        "rag_available": False,
        "automatic_restart": True,
    }
    assert calls == [["restart", "agent"]]
    assert runtime_config.memory_enabled() is True
    assert client.get("/setup/features").json()["genui_enabled"] is True


def test_mcp_with_a_stdio_server_needs_the_slack_gateway_off(client, monkeypatch, tmp_path):
    config = tmp_path / "mcp.json"
    config.write_text('{"mcpServers": {"files": {"command": "npx", "args": ["secret"]}}}')
    monkeypatch.setattr(settings, "mcp_config", str(config))
    monkeypatch.setattr(settings, "mcp_enabled", False)
    monkeypatch.delenv("SLACK_GATEWAY_ENABLED", raising=False)
    wanted = dict.fromkeys(
        ["genui_enabled", "genui_widgets_enabled", "memory_enabled", "subagents_enabled"], False
    ) | {"mcp_enabled": True}

    assert client.post("/setup/features", json=wanted).status_code == 422
    assert runtime_config.mcp_enabled() is False

    monkeypatch.setenv("SLACK_GATEWAY_ENABLED", "false")
    response = client.post("/setup/features", json=wanted)

    assert response.json()["mcp_enabled"] is True
    assert response.json()["mcp_servers"] == [{"name": "files", "transport": "stdio"}]
    assert "secret" not in response.text


def test_a_failed_restart_keeps_the_saved_features(client, monkeypatch):
    monkeypatch.setattr(settings, "simxai_agent_restart_cmd", "no-such-command-simxai")
    wanted = dict.fromkeys(
        ["genui_enabled", "genui_widgets_enabled", "memory_enabled", "subagents_enabled"], True
    )

    response = client.post("/setup/features", json=wanted)

    assert response.status_code == 500
    assert runtime_config.subagents_enabled() is True


@pytest.fixture
def mcp_file(tmp_path, monkeypatch):
    path = tmp_path / "mcp.json"
    monkeypatch.setattr(settings, "mcp_config", str(path))
    monkeypatch.setattr(settings, "mcp_enabled", False)

    async def two_tools(name, server):
        return 2

    monkeypatch.setattr(setup_routes, "_count_mcp_tools", two_tools)
    return path


def test_a_url_server_is_added_and_removed_without_returning_the_token(client, mcp_file):
    request = {"name": "docs", "url": "https://example.com/mcp", "token": "s3cret"}
    response = client.post("/setup/mcp", json=request)

    assert response.status_code == 200
    assert response.json()["mcp_servers"] == [{"name": "docs", "transport": "http"}]
    assert "s3cret" not in response.text
    assert json.loads(mcp_file.read_text())["mcpServers"]["docs"]["headers"] == {
        "Authorization": "Bearer s3cret"
    }
    assert client.post("/setup/mcp", json=request).status_code == 409
    assert client.delete("/setup/mcp/docs").json()["mcp_servers"] == []
    assert client.delete("/setup/mcp/docs").status_code == 404


@pytest.mark.parametrize(
    "request_body",
    [
        {"name": "bad name", "url": "https://example.com/mcp"},
        {"name": "docs", "url": "file:///etc/passwd"},
        {"name": "docs", "command": "bash"},
    ],
)
def test_only_url_servers_can_be_added(client, mcp_file, request_body):
    assert client.post("/setup/mcp", json=request_body).status_code == 422
    assert not mcp_file.exists()


def test_command_servers_and_broken_files_are_left_alone(client, mcp_file):
    mcp_file.write_text('{"mcpServers": {"local": {"command": "python"}}}')
    assert client.delete("/setup/mcp/local").status_code == 409
    assert "local" in mcp_file.read_text()

    mcp_file.write_text("not json")
    request = {"name": "docs", "url": "https://example.com/mcp"}
    assert client.post("/setup/mcp", json=request).status_code == 500
    assert mcp_file.read_text() == "not json"
