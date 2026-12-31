import json
from pathlib import Path

import pytest
from src.config import runtime_config
from src.config.runtime_config import (
    LLMConfig,
    client_api_key,
    config_source,
    llm_config,
    normalize_provider,
    save_llm_config,
    saved_config,
    setup_file_path,
)
from src.config.settings import Settings, settings


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "simxai_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "llm_provider", "openai-compatible")
    monkeypatch.setattr(settings, "llm_base_url", "http://localhost:11434")
    monkeypatch.setattr(settings, "llm_api_key", None)
    monkeypatch.setattr(settings, "agent_model", "env-model")
    return tmp_path


def _config(**overrides) -> LLMConfig:
    values = {
        "provider": "openai-compatible",
        "base_url": "http://gpu-host:8000/v1",
        "api_key": "secret-key",
        "agent_model": "served-model",
    }
    values.update(overrides)
    return LLMConfig(**values)


def test_normalize_provider_accepts_aliases_and_rejects_unknown():
    assert normalize_provider(" OpenAI ") == "openai-compatible"
    assert normalize_provider("openai_compatible") == "openai-compatible"
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        normalize_provider("anthropic")
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        normalize_provider("anthropic")


def test_the_settings_file_lives_in_the_data_dir(data_dir):
    assert setup_file_path() == data_dir / "simxai.json"


def test_older_files_are_read_and_kept_on_the_first_save(data_dir):
    (data_dir / "config").mkdir()
    (data_dir / "config" / "llm.json").write_text(
        json.dumps({"provider": "openai", "base_url": "http://old/v1", "agent_model": "old"})
    )
    (data_dir / "config" / "app.json").write_text(json.dumps({"memory_enabled": True}))

    assert llm_config().agent_model == "old"
    runtime_config.save_app_settings({"thinking_enabled": False})

    saved = json.loads((data_dir / "simxai.json").read_text())
    assert saved["llm"]["agent_model"] == "old"
    assert saved["settings"] == {"memory_enabled": True, "thinking_enabled": False}


def test_no_data_dir_means_no_setup_file(monkeypatch):
    monkeypatch.setattr(settings, "simxai_data_dir", "")
    assert setup_file_path() is None
    assert saved_config() is None
    with pytest.raises(RuntimeError, match="SIMXAI_DATA_DIR"):
        save_llm_config(_config())


def test_saved_config_round_trips(data_dir):
    path = save_llm_config(_config())

    assert path.exists()
    stored = json.loads(path.read_text(encoding="utf-8"))["llm"]
    assert stored["api_key"] == "secret-key"
    assert stored["agent_model"] == "served-model"
    assert saved_config() == _config()


def test_saved_config_takes_precedence_over_environment(data_dir):
    assert llm_config().agent_model == "env-model"
    save_llm_config(_config(agent_model="saved-model", api_key=None))

    assert llm_config().agent_model == "saved-model"
    assert config_source() == "saved"


def test_changes_to_the_file_are_picked_up_without_restart(data_dir):
    save_llm_config(_config(agent_model="first"))
    assert llm_config().agent_model == "first"

    save_llm_config(_config(agent_model="second"))
    assert llm_config().agent_model == "second"


def test_corrupt_setup_file_falls_back_to_environment(data_dir):
    path = setup_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    assert saved_config() is None
    assert llm_config().agent_model == "env-model"


def test_config_source_reports_none_when_nothing_is_configured(data_dir, monkeypatch):
    monkeypatch.setattr(runtime_config, "_explicit_settings_fields", lambda: set())
    assert config_source() == "none"


def test_config_source_reports_environment_when_explicitly_set(data_dir, monkeypatch):
    monkeypatch.setattr(
        runtime_config, "_explicit_settings_fields", lambda: {"agent_model", "llm_base_url"}
    )
    assert config_source() == "environment"


def test_module_exposes_supported_providers():
    assert runtime_config.SUPPORTED_PROVIDERS == ("openai-compatible",)


def test_client_api_key_uses_placeholder_for_openai_compatible_without_key():
    assert client_api_key(_config(api_key=None)) == "not-needed"


def test_client_api_key_returns_the_real_key_when_present():
    assert client_api_key(_config(api_key="real-key")) == "real-key"


def test_corrupt_setup_file_is_ignored(data_dir):
    path = setup_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    assert saved_config() is None
    assert config_source() == "environment"


def test_environment_alias_resolves_to_canonical_provider(data_dir, monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "  OpenAI ")

    config = llm_config()

    assert config.provider == "openai-compatible"
    assert client_api_key(config) == "not-needed"


def test_environment_unknown_provider_does_not_raise(data_dir, monkeypatch, caplog):
    monkeypatch.setattr(settings, "llm_provider", " Anthropic ")

    with caplog.at_level("WARNING", logger="src.config.runtime_config"):
        config = llm_config()

    assert config.provider == "anthropic"
    assert "Unsupported LLM provider" in caplog.text


def test_the_data_dir_defaults_to_the_user_home(monkeypatch):
    monkeypatch.delenv("SIMXAI_DATA_DIR", raising=False)

    assert Settings(_env_file=None).simxai_data_dir == str(Path.home() / ".simxai")
    assert Settings(_env_file=None, simxai_data_dir="").simxai_data_dir.endswith(".simxai")


def test_the_mcp_config_defaults_to_the_data_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("MCP_CONFIG", raising=False)

    default = Settings(_env_file=None, simxai_data_dir=str(tmp_path))
    explicit = Settings(_env_file=None, mcp_config="/elsewhere/mcp.json")

    assert default.mcp_config == str(tmp_path / "mcp.json")
    assert explicit.mcp_config == "/elsewhere/mcp.json"


def test_uploads_default_to_the_data_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("UPLOAD_DIR", raising=False)

    default = Settings(_env_file=None, simxai_data_dir=str(tmp_path))

    assert default.upload_dir == str(tmp_path / "uploads")


def test_a_saved_value_that_beats_the_environment_is_logged_once_without_values(
    data_dir, monkeypatch, caplog
):
    monkeypatch.setattr(runtime_config, "_reported_overrides", set())
    monkeypatch.setattr(
        runtime_config, "_explicit_settings_fields", lambda: {"agent_model", "llm_api_key"}
    )
    monkeypatch.setattr(settings, "llm_api_key", "env-secret")
    save_llm_config(_config())

    llm_config()
    llm_config()

    messages = [record.getMessage() for record in caplog.records]
    assert sum(message.startswith("AGENT_MODEL is taken from") for message in messages) == 1
    assert sum(message.startswith("LLM_API_KEY is taken from") for message in messages) == 1
    assert not any(message.startswith("LLM_BASE_URL") for message in messages)
    assert not any(value in caplog.text for value in ("secret-key", "env-secret"))
