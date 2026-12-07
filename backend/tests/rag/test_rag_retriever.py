"""Retrieval through the scope filter: a model never sees another model's documents."""

import pytest
from rag_fakes import FakeEmbedder, InMemoryStore

from src.rag.core.retrieval import (
    DenseRetriever,
    HybridRetriever,
    KeywordRetriever,
    build_retriever,
    plan_retrieval,
)
from src.rag.core.types import Chunk, RagConfig, Scope


def _ingest(store: InMemoryStore, embedder: FakeEmbedder, doc: str, scope: str, text: str) -> None:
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


def _retriever():
    store, embedder = InMemoryStore(), FakeEmbedder()
    return store, DenseRetriever(store=store, embedder=embedder)


def test_model_search_returns_its_own_and_global_documents_only():
    store, retriever = _retriever()
    embedder = FakeEmbedder()
    _ingest(store, embedder, "a-paper", "model-a", "shap values explain model a")
    _ingest(store, embedder, "b-paper", "model-b", "shap values explain model b")
    _ingest(store, embedder, "shared", "global", "shap is a global method")

    chunks = retriever.retrieve("shap values", RagConfig(scope=Scope.for_model("model-a")))

    assert {c.document_id for c in chunks} == {"a-paper", "shared"}


def test_model_b_never_receives_model_a_documents_even_when_they_match_best():
    store, retriever = _retriever()
    embedder = FakeEmbedder()
    _ingest(store, embedder, "a-paper", "model-a", "counterfactual explanations for loans")
    _ingest(store, embedder, "b-paper", "model-b", "unrelated text about trees")

    chunks = retriever.retrieve(
        "counterfactual explanations for loans", RagConfig(scope=Scope.for_model("model-b"))
    )

    assert all(c.scope in ("global", "model-b") for c in chunks)
    assert "a-paper" not in {c.document_id for c in chunks}


def test_global_only_search_excludes_every_model_document():
    store, retriever = _retriever()
    embedder = FakeEmbedder()
    _ingest(store, embedder, "a-paper", "model-a", "lime local surrogate")
    _ingest(store, embedder, "shared", "global", "lime local surrogate background")

    chunks = retriever.retrieve("lime local surrogate", RagConfig())

    assert [c.document_id for c in chunks] == ["shared"]


def test_top_k_caps_the_number_of_passages():
    store, retriever = _retriever()
    embedder = FakeEmbedder()
    for index in range(6):
        _ingest(store, embedder, f"doc{index}", "global", f"feature importance {index}")

    chunks = retriever.retrieve("feature importance", RagConfig(top_k=3))

    assert len(chunks) == 3


def test_the_store_is_always_searched_with_the_scope_labels():
    store, retriever = _retriever()

    retriever.retrieve("anything", RagConfig(scope=Scope.for_model("model-a")))

    assert store.searched_labels == [("global", "model-a")]


# --- keyword and hybrid arms: same interface, same scope filter --------------------------------


def _seed(store: InMemoryStore) -> None:
    embedder = FakeEmbedder()
    _ingest(store, embedder, "a-paper", "model-a", "lime local surrogate for model a")
    _ingest(store, embedder, "shared", "global", "lime local surrogate background")
    _ingest(store, embedder, "other", "model-b", "unrelated text about trees")


@pytest.mark.parametrize("arm", ["tsvector", "bm25"])
def test_keyword_arms_apply_the_scope_filter(arm):
    store = InMemoryStore()
    _seed(store)
    retriever = KeywordRetriever(store=store, engine=arm)

    chunks = retriever.retrieve("lime surrogate", RagConfig(scope=Scope.for_model("model-b")))

    assert [c.document_id for c in chunks] == ["shared"]
    assert store.keyword_calls == [(arm, ("global", "model-b"))]


@pytest.mark.parametrize("arm", ["dense", "tsvector", "bm25", "hybrid"])
def test_no_arm_returns_another_models_document(arm):
    store = InMemoryStore()
    _seed(store)
    retriever = build_retriever(arm, store=store, embedder=FakeEmbedder())
    config = RagConfig(scope=Scope.for_model("model-b"), top_k=5, retriever=arm)

    chunks = retriever.retrieve("lime local surrogate", config)

    assert "a-paper" not in {c.document_id for c in chunks}


def test_hybrid_fuses_both_arms_and_returns_top_k():
    store = InMemoryStore()
    _seed(store)
    retriever = HybridRetriever(
        dense=DenseRetriever(store=store, embedder=FakeEmbedder()),
        keyword=KeywordRetriever(store=store, engine="bm25"),
    )

    chunks = retriever.retrieve("lime local surrogate", RagConfig(top_k=1, retriever="hybrid"))

    assert [c.document_id for c in chunks] == ["shared"]


def test_plan_keeps_the_requested_arm_when_an_embedder_is_present():
    assert plan_retrieval("hybrid", has_embedder=True).mode == "hybrid"
    assert plan_retrieval("dense", has_embedder=True).mode == "dense"
    assert plan_retrieval("tsvector", has_embedder=True).mode == "tsvector"


@pytest.mark.parametrize("requested", ["dense", "hybrid"])
def test_without_an_embedder_vector_arms_degrade_to_bm25(requested):
    plan = plan_retrieval(requested, has_embedder=False)

    assert plan.arm == "bm25"
    assert plan.mode == "bm25 (no embedder)"


def test_keyword_arms_run_without_an_embedder():
    plan = plan_retrieval("bm25", has_embedder=False)

    assert (plan.arm, plan.mode) == ("bm25", "bm25")


def test_an_unknown_retriever_name_is_refused():
    with pytest.raises(ValueError):
        plan_retrieval("colbert", has_embedder=True)


def test_building_a_vector_arm_without_an_embedder_is_refused():
    with pytest.raises(ValueError):
        build_retriever("hybrid", store=InMemoryStore(), embedder=None)
