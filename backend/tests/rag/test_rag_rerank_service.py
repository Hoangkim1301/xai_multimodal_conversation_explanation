"""Reranker wiring: per-query toggle, skip on failure, endpoint and LLM transports (all faked)."""

import json

import httpx
import pytest
from langchain_core.messages import AIMessage
from rag_fakes import FakeEmbedder, InMemoryStore

from src.config.runtime_config import LLMConfig
from src.config.settings import settings
from src.rag import service
from src.rag.core.rerank import LLM_MAX_CANDIDATES, RerankerUnavailable
from src.rag.core.types import Chunk, RagConfig, Scope
from src.rag.plugins import rerankers
from src.rag.plugins.rerankers import ENDPOINT_MODEL, EndpointReranker, LlmReranker

LLM_CONFIG = LLMConfig(
    provider="openai-compatible",
    base_url="http://llm.example/v1",
    api_key="test-key",
    agent_model="agent-model",
)


def _put(store, embedder, doc, text, scope="global"):
    chunk = Chunk(
        chunk_id=f"{doc}:0",
        document_id=doc,
        text=text,
        source=f"{doc}.md",
        scope=scope,
        start=0,
        end=len(text),
    )
    store.replace_document(doc, [chunk], embedder.embed_documents([text]))


@pytest.fixture
def store():
    store = InMemoryStore()
    embedder = FakeEmbedder()
    _put(store, embedder, "alpha", "alpha alpha alpha features")
    _put(store, embedder, "beta", "alpha beta")
    _put(store, embedder, "gamma", "zeta unrelated tokens")
    return store


@pytest.fixture
def runtime(monkeypatch, store):
    built = service.RagRuntime(store=store, embedder=FakeEmbedder(), chunker=None)
    monkeypatch.setattr(service, "runtime", lambda: built)
    monkeypatch.setattr(settings, "rag_retriever", "dense")
    monkeypatch.setattr(settings, "rag_reranker_timeout_s", 5.0)
    return built


class PreferZeta:
    """Puts the passage that mentions 'zeta' first. Records the documents it was given."""

    def __init__(self):
        self.seen: list[str] = []

    def rerank(self, query, docs):
        self.seen = [d.document_id for d in docs]
        return sorted(docs, key=lambda d: "zeta" not in d.text)


def _use_reranker(monkeypatch, reranker):
    monkeypatch.setattr(rerankers, "build_reranker", lambda kind: reranker)


def test_the_reranker_is_toggled_per_query_through_the_config(runtime, monkeypatch):
    reranker = PreferZeta()
    _use_reranker(monkeypatch, reranker)

    off, off_mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="none"))
    on, on_mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="endpoint"))

    assert [c.document_id for c in off] == ["alpha"]
    assert [c.document_id for c in on] == ["gamma"]
    assert off_mode == "dense"
    assert on_mode == "dense, reranked by endpoint"


def test_the_candidate_pool_is_larger_than_top_k_when_reranking(runtime, monkeypatch):
    reranker = PreferZeta()
    _use_reranker(monkeypatch, reranker)

    chunks, _ = service.retrieve("alpha", RagConfig(top_k=1, reranker="llm"))

    assert len(chunks) == 1
    assert sorted(reranker.seen) == ["alpha", "beta", "gamma"]


def test_a_reranker_that_cannot_be_built_is_skipped_and_named_in_the_mode(runtime, monkeypatch):
    def unavailable(kind):
        raise RerankerUnavailable("no reranker endpoint: set RAG_RERANKER_BASE_URL")

    monkeypatch.setattr(rerankers, "build_reranker", unavailable)

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=2, reranker="endpoint"))

    assert [c.document_id for c in chunks] == ["alpha", "beta"]
    assert mode == "dense, rerank skipped: no reranker endpoint: set RAG_RERANKER_BASE_URL"


def test_a_failing_reranker_still_returns_the_retrieved_passages(runtime, monkeypatch):
    class Failing:
        def rerank(self, query, docs):
            raise httpx.ConnectError("connection refused")

    _use_reranker(monkeypatch, Failing())

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="endpoint"))

    assert [c.document_id for c in chunks] == ["alpha"]
    assert mode.startswith("dense, rerank skipped: ConnectError")


def test_search_passages_reads_the_reranker_from_settings(runtime, monkeypatch):
    _use_reranker(monkeypatch, PreferZeta())
    monkeypatch.setattr(settings, "rag_reranker", "endpoint")
    monkeypatch.setattr(settings, "rag_top_k", 1)

    text, _artifact = service.search_passages("alpha", None)

    assert "mode: dense, reranked by endpoint" in text
    assert "gamma.md" in text


def test_an_endpoint_without_any_url_is_skipped_not_fatal(runtime, monkeypatch):
    monkeypatch.setattr(settings, "rag_reranker_base_url", "")
    monkeypatch.setattr(
        rerankers,
        "llm_config",
        lambda: LLMConfig(provider="openai-compatible", base_url="", api_key=None, agent_model="m"),
    )

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="endpoint"))

    assert [c.document_id for c in chunks] == ["alpha"]
    assert "rerank skipped: no reranker endpoint" in mode


# --- endpoint transport: fake HTTP ---------------------------------------------------------------


def _endpoint(handler, api_key="secret-key"):
    return EndpointReranker(
        base_url="http://rerank.example/v1/",
        model=ENDPOINT_MODEL,
        api_key=api_key,
        timeout_s=5,
        transport=httpx.MockTransport(handler),
    )


def _docs():
    return [
        Chunk("a", "a", "weather report", "a.md", "global", 0, 14),
        Chunk("b", "b", "shap attributes features", "b.md", "global", 0, 24),
    ]


def test_endpoint_posts_the_cohere_body_to_rerank_under_the_base_url():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read().decode()
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.98, "document": {"text": "x"}},
                    {"index": 0, "relevance_score": 0.01, "document": {"text": "y"}},
                ]
            },
        )

    ranked = _endpoint(handler).rerank("what is shap", _docs())

    assert seen["url"] == "http://rerank.example/v1/rerank"
    assert seen["auth"] == "Bearer secret-key"
    assert json.loads(seen["body"]) == {
        "model": "qwen3-reranker-0.6b",
        "query": "what is shap",
        "documents": ["weather report", "shap attributes features"],
    }
    assert [c.chunk_id for c in ranked] == ["b", "a"]


def test_endpoint_sends_no_authorization_header_without_a_key():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 0.1},
                    {"index": 1, "relevance_score": 0.2},
                ]
            },
        )

    _endpoint(handler, api_key=None).rerank("q", _docs())

    assert seen["auth"] is None


def test_endpoint_http_error_raises_so_the_caller_skips(runtime, monkeypatch):
    def handler(request):
        return httpx.Response(500, json={"error": "boom"})

    _use_reranker(monkeypatch, _endpoint(handler))

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="endpoint"))

    assert [c.document_id for c in chunks] == ["alpha"]
    assert "rerank skipped: HTTPStatusError" in mode
    assert "500" in mode


def test_endpoint_timeout_is_skipped(runtime, monkeypatch):
    def handler(request):
        raise httpx.ReadTimeout("read timed out", request=request)

    _use_reranker(monkeypatch, _endpoint(handler))

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="endpoint"))

    assert [c.document_id for c in chunks] == ["alpha"]
    assert "rerank skipped: ReadTimeout" in mode


def test_build_reranker_uses_the_default_model_and_the_llm_base_url(monkeypatch):
    monkeypatch.setattr(rerankers, "llm_config", lambda: LLM_CONFIG)
    monkeypatch.setattr(settings, "rag_reranker_model", "")
    monkeypatch.setattr(settings, "rag_reranker_base_url", "")

    reranker = rerankers.build_reranker("endpoint")

    assert isinstance(reranker, EndpointReranker)
    assert reranker._url == "http://llm.example/v1/rerank"
    assert reranker._model == "qwen3-reranker-0.6b"


def test_build_reranker_prefers_its_own_model_and_url(monkeypatch):
    monkeypatch.setattr(rerankers, "llm_config", lambda: LLM_CONFIG)
    monkeypatch.setattr(settings, "rag_reranker_model", "my-reranker")
    monkeypatch.setattr(settings, "rag_reranker_base_url", "http://other.example/v1")

    reranker = rerankers.build_reranker("endpoint")

    assert reranker._url == "http://other.example/v1/rerank"
    assert reranker._model == "my-reranker"


# --- llm reranker: one bounded chat call ---------------------------------------------------------


class FakeChat:
    def __init__(self, reply):
        self.reply = reply
        self.tags = None
        self.prompts: list[str] = []

    def with_config(self, config):
        self.tags = config.get("tags")
        return self

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        return AIMessage(content=self.reply)


def test_build_reranker_llm_tags_the_call_nostream(monkeypatch):
    chat = FakeChat('{"scores": [1]}')
    monkeypatch.setattr("src.agent.llm_factory.create_llm", lambda **kwargs: chat, raising=True)

    reranker = rerankers.build_reranker("llm")

    assert isinstance(reranker, LlmReranker)
    assert chat.tags == ["nostream"]


def test_llm_reranker_orders_by_its_scores():
    chat = FakeChat('{"scores": [2, 9, 5]}')
    docs = [_docs()[0], _docs()[1], Chunk("c", "c", "third", "c.md", "global", 0, 5)]

    ranked = LlmReranker(llm=chat).rerank("q", docs)

    assert [c.chunk_id for c in ranked] == ["b", "c", "a"]


def test_llm_reranker_keeps_candidates_beyond_its_limit_after_the_scored_ones():
    count = LLM_MAX_CANDIDATES + 2
    docs = [Chunk(f"d{i}", f"d{i}", f"text {i}", "x.md", "global", 0, 1) for i in range(count)]
    scores = ",".join(str(i) for i in range(LLM_MAX_CANDIDATES))
    chat = FakeChat(f'{{"scores": [{scores}]}}')

    ranked = LlmReranker(llm=chat).rerank("q", docs)

    assert len(chat.prompts) == 1
    assert f"[{LLM_MAX_CANDIDATES - 1}] text" in chat.prompts[0]
    assert f"[{LLM_MAX_CANDIDATES}] text" not in chat.prompts[0]
    assert [c.chunk_id for c in ranked[-2:]] == [f"d{count - 2}", f"d{count - 1}"]


def test_llm_reranker_with_a_bad_reply_is_skipped(runtime, monkeypatch):
    _use_reranker(monkeypatch, LlmReranker(llm=FakeChat("I think alpha is best.")))

    chunks, mode = service.retrieve("alpha", RagConfig(top_k=1, reranker="llm"))

    assert [c.document_id for c in chunks] == ["alpha"]
    assert mode == "dense, rerank skipped: LLM reranker reply had no JSON object"


def test_search_scope_still_applies_with_a_reranker(runtime, monkeypatch):
    _put(runtime.store, FakeEmbedder(), "secret", "zeta private model a", scope="model-a")
    reranker = PreferZeta()
    _use_reranker(monkeypatch, reranker)

    chunks, _ = service.retrieve(
        "zeta", RagConfig(scope=Scope.for_model("model-b"), top_k=1, reranker="endpoint")
    )

    assert "secret" not in reranker.seen
    assert "secret" not in {c.document_id for c in chunks}
