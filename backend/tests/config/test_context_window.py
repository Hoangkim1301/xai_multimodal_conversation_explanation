import pytest

from src.config.settings import Settings


@pytest.mark.parametrize(
    ("raw", "tokens"),
    [("256000", 256000), ("256k", 256000), ("128K", 128000), ("1.5m", 1500000), ("32_768", 32768)],
)
def test_context_window_accepts_a_count_or_a_k_suffix(monkeypatch, raw, tokens):
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", raw)
    assert Settings(_env_file=None).llm_context_window == tokens


def test_context_window_defaults_to_256k_when_unset_or_blank(monkeypatch):
    monkeypatch.delenv("LLM_CONTEXT_WINDOW", raising=False)
    assert Settings(_env_file=None).llm_context_window == 256_000
    monkeypatch.setenv("LLM_CONTEXT_WINDOW", "")
    assert Settings(_env_file=None).llm_context_window == 256_000


def test_the_health_route_reports_the_context_window(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from src.api.routes import health
    from src.config.settings import settings

    monkeypatch.setattr(settings, "llm_context_window", 131_072)
    app = FastAPI()
    app.include_router(health.router)
    assert TestClient(app).get("/health").json()["context_window"] == 131_072
