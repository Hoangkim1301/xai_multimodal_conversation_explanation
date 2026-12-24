from src.config.runtime_config import LLMConfig
from src.config.settings import settings
from src.rag.plugins import embedding


def test_the_embedder_follows_a_connection_entered_after_it_was_built(monkeypatch):
    connection = {"url": "http://localhost:8000/v1"}
    monkeypatch.setattr(settings, "rag_embed_model", "bge-m3")
    monkeypatch.setattr(settings, "rag_embed_base_url", "")
    monkeypatch.setattr(
        embedding,
        "llm_config",
        lambda: LLMConfig("openai-compatible", connection["url"], None, "model"),
    )
    embedder = embedding.build_embedder()

    connection["url"] = "http://entered-later:8000/v1"

    assert embedder._current().openai_api_base == "http://entered-later:8000/v1"
