"""Bounded requests on the RAG side: the VLM parser and the LLM reranker pass their timeouts to
create_llm. Chat streaming passes none (covered in tests/agent/test_llm_factory.py)."""

from src.agent import llm_factory
from src.config.settings import Settings, settings
from src.rag.plugins import parsers, rerankers


def test_the_vlm_parse_timeout_defaults_to_two_minutes():
    assert Settings(_env_file=None).rag_parser_timeout_s == 120.0


def test_the_vlm_parser_bounds_each_request_by_the_configured_timeout(monkeypatch):
    seen = {}

    def fake_create_llm(**kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(llm_factory, "create_llm", fake_create_llm)

    parsers.build_parser("vlm", concurrency=1, dpi=110, timeout_s=77.0)

    assert seen["timeout_s"] == 77.0
    assert seen["reasoning"] is False


def test_the_llm_reranker_request_is_bounded_by_the_reranker_timeout(monkeypatch):
    seen = {}

    def fake_create_llm(**kwargs):
        seen.update(kwargs)
        return _FakeRunnable()

    monkeypatch.setattr(llm_factory, "create_llm", fake_create_llm)
    monkeypatch.setattr(settings, "rag_reranker_timeout_s", 4.5)

    rerankers.build_reranker("llm")

    assert seen["timeout_s"] == 4.5


class _FakeRunnable:
    def with_config(self, _config):
        return self
