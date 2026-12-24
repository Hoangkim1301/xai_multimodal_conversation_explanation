import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from src.api.routes import setup
from src.config import runtime_config
from src.config.settings import settings
from src.rag.plugins import embedding


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "simxai_data_dir", str(tmp_path))
    monkeypatch.setattr(settings, "rag_enabled", False)
    app = FastAPI()
    app.include_router(setup.router)
    return TestClient(app)


def _fake_model(monkeypatch, size: int) -> list[tuple]:
    calls = []

    class Fake:
        def embed_query(self, text):
            return [0.0] * size

    monkeypatch.setattr(embedding, "embedding_client", lambda *args: calls.append(args) or Fake())
    return calls


def test_another_server_never_gets_the_chat_servers_key(client, monkeypatch):
    calls = _fake_model(monkeypatch, settings.rag_embed_dim)
    body = {"mode": "custom", "model": "bge-m3", "base_url": "http://embed:1/v1", "api_key": "k"}

    saved = client.post("/setup/embedding", json=body).json()

    assert calls == [("bge-m3", "http://embed:1/v1", "k", False)]
    assert saved == {"mode": "custom", "model": "bge-m3", "base_url": "http://embed:1/v1",
                     "api_key_set": True}  # fmt: skip
    assert runtime_config.embedding_config().use_llm_key is False


def test_a_blank_key_is_kept_only_for_the_same_address(client, monkeypatch):
    _fake_model(monkeypatch, settings.rag_embed_dim)
    body = {"mode": "custom", "model": "bge-m3", "base_url": "http://embed:1/v1", "api_key": "k"}
    client.post("/setup/embedding", json=body)

    client.post("/setup/embedding", json={**body, "api_key": ""})
    assert runtime_config.embedding_config().api_key == "k"

    client.post("/setup/embedding", json={**body, "api_key": "", "base_url": "http://other/v1"})
    assert runtime_config.embedding_config().api_key is None


def test_a_model_with_another_vector_size_is_not_saved(client, monkeypatch):
    _fake_model(monkeypatch, settings.rag_embed_dim + 1)

    response = client.post("/setup/embedding", json={"mode": "llm", "model": "big"})

    assert response.status_code == 422
    assert runtime_config.saved_embedding() == {}


def test_no_embedding_model_means_no_embedder(client):
    client.post("/setup/embedding", json={"mode": "none"})

    assert embedding.build_embedder() is None


def test_thinking_is_saved_and_on_until_switched_off(client):
    assert client.get("/setup/preferences").json()["thinking_enabled"] is True

    client.post("/setup/preferences", json={"thinking_enabled": False})

    assert runtime_config.thinking_enabled() is False
