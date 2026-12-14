"""Rerankers behind ``RAG_RERANKER``: ``endpoint`` (Cohere-style ``/rerank`` route) and ``llm``.

Both satisfy ``core.types.Reranker``. ``build_reranker`` reads the settings per call (the factory
runs once per query, so a settings change applies at the next query). Errors raised here are
turned into a skip by ``core.rerank.retrieve_reranked``.
"""

from __future__ import annotations

from typing import Any

import httpx
from langchain_core.messages import HumanMessage

from src.agent.message_utils import message_content_to_text
from src.config.runtime_config import llm_config
from src.config.settings import settings
from src.rag.core.rerank import (
    LLM_MAX_CANDIDATES,
    RerankerUnavailable,
    order_by_scores,
    parse_llm_scores,
    scores_from_rerank_results,
    scoring_prompt,
)
from src.rag.core.types import Chunk, Reranker

ENDPOINT_MODEL = "qwen3-reranker-0.6b"
"""Reranker verified on the university endpoint (docs/plans/document-rag-spike-results.md)."""

LLM_MAX_TOKENS = 512
"""The LLM reranker replies with one short JSON object: a list of scores."""


class EndpointReranker:
    """``POST {base}/rerank`` with ``{model, query, documents}``. Reads ``results[]`` by index."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = f"{base_url.rstrip('/')}/rerank"
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout_s = timeout_s
        self._transport = transport

    def rerank(self, query: str, docs: list[Chunk]) -> list[Chunk]:
        body = {"model": self._model, "query": query, "documents": [d.text for d in docs]}
        with httpx.Client(
            timeout=self._timeout_s, headers=self._headers, transport=self._transport
        ) as client:
            response = client.post(self._url, json=body)
        response.raise_for_status()
        return order_by_scores(docs, scores_from_rerank_results(response.json(), len(docs)))


class LlmReranker:
    """One chat call scores the first ``max_candidates`` passages with JSON scores.

    Passages beyond the limit keep their retrieved order after the scored ones.
    """

    def __init__(self, *, llm: Any, max_candidates: int = LLM_MAX_CANDIDATES) -> None:
        self._llm = llm
        self._max = max(1, max_candidates)

    def rerank(self, query: str, docs: list[Chunk]) -> list[Chunk]:
        head, tail = docs[: self._max], docs[self._max :]
        if not head:
            return list(tail)
        reply = self._llm.invoke([HumanMessage(content=scoring_prompt(query, head))])
        scores = parse_llm_scores(message_content_to_text(reply.content), len(head))
        return order_by_scores(head, scores) + list(tail)


def build_reranker(kind: str) -> Reranker:
    """The reranker named by ``RAG_RERANKER`` (``endpoint`` or ``llm``).

    Raises ``RerankerUnavailable`` when the endpoint has no URL. Other errors (for example a
    broken LLM config) propagate; the caller turns them into a skip.
    """
    config = llm_config()
    model = settings.rag_reranker_model.strip()
    base_url = settings.rag_reranker_base_url.strip()
    if kind == "endpoint":
        base = base_url or config.base_url
        if not base:
            raise RerankerUnavailable(
                "no reranker endpoint: set RAG_RERANKER_BASE_URL or LLM_BASE_URL"
            )
        return EndpointReranker(
            base_url=base,
            model=model or ENDPOINT_MODEL,
            api_key=config.api_key,
            timeout_s=settings.rag_reranker_timeout_s,
        )
    if kind == "llm":
        from src.agent.llm_factory import create_llm

        # The caller already gives up after RAG_RERANKER_TIMEOUT_S; bounding the request too
        # stops the abandoned call from holding its worker thread.
        llm = create_llm(
            reasoning=False,
            temperature=0,
            max_tokens=LLM_MAX_TOKENS,
            model=model or None,
            base_url=base_url or None,
            timeout_s=settings.rag_reranker_timeout_s,
        )
        return LlmReranker(llm=llm.with_config({"tags": ["nostream"]}))
    raise ValueError(f"Unknown reranker '{kind}': use none, endpoint or llm.")
