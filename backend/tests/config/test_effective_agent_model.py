import json

from src.config.runtime_config import supports_thinking_toggle
from src.config.settings import Settings


def _settings(**kwargs):
    return Settings(_env_file=None, **kwargs)


def test_effective_model_defaults_to_agent_model():
    assert _settings(agent_model="fixed").effective_agent_model == "fixed"


def test_effective_model_follows_active_model_file(tmp_path):
    active = tmp_path / "active_model.json"
    settings = _settings(agent_model="fixed", active_model_file=str(active))
    assert settings.effective_agent_model == "fixed"  # file not written yet

    active.write_text(json.dumps({"id": "a", "served_name": "Qwen/Qwen3.8-27B-FP8"}))
    assert settings.effective_agent_model == "Qwen/Qwen3.8-27B-FP8"

    active.write_text(json.dumps({"id": "b", "served_name": "gpt-oss-120b"}))
    assert settings.effective_agent_model == "gpt-oss-120b"


def test_effective_model_ignores_corrupt_file(tmp_path):
    active = tmp_path / "active_model.json"
    active.write_text("{not json")
    settings = _settings(agent_model="fixed", active_model_file=str(active))
    assert settings.effective_agent_model == "fixed"


def test_thinking_toggle_covers_qwen_variants_only(tmp_path):
    active = tmp_path / "active_model.json"
    settings = _settings(
        agent_model="x", llm_provider="openai-compatible", active_model_file=str(active)
    )
    for name, expected in [
        ("Qwen/Qwen3.8-27B", True),
        ("Qwen/Qwen3.8-27B-FP8", True),
        ("qwen-3.8-27b", True),
        ("gpt-oss-120b", False),
    ]:
        active.write_text(json.dumps({"served_name": name}))
        assert supports_thinking_toggle(settings.effective_agent_model) is expected
