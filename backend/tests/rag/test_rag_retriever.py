"""Dense retrieval through the scope filter: a model never sees another model's documents."""

from rag_fakes import FakeEmbedder, InMemoryStore

from src.rag.core.retrieval import DenseRetriever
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
