"""Pure core of the document RAG plugin: scope labels, ids and passage formatting."""

import pytest

from src.rag.core.format import format_passages
from src.rag.core.ids import chunk_id, document_id
from src.rag.core.types import Chunk, Scope


def _chunk(index: int, text: str, source: str = "notes.md", start: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"doc:{index}",
        document_id="doc",
        text=text,
        source=source,
        scope="global",
        start=start,
        end=start + len(text),
    )


def test_global_scope_only_matches_global_documents():
    assert Scope.global_only().labels() == ("global",)
    assert Scope.for_model(None).labels() == ("global",)


def test_model_scope_matches_global_and_that_model_only():
    assert Scope.for_model("model-a").labels() == ("global", "model-a")


def test_model_id_cannot_collide_with_the_global_label():
    with pytest.raises(ValueError):
        Scope.for_model("global")


def test_document_id_is_stable_for_same_scope_name_and_content():
    first = document_id(scope="global", source="a.md", content=b"hello")
    assert first == document_id(scope="global", source="a.md", content=b"hello")


def test_document_id_changes_with_scope_or_content():
    base = document_id(scope="global", source="a.md", content=b"hello")
    assert base != document_id(scope="model-a", source="a.md", content=b"hello")
    assert base != document_id(scope="global", source="a.md", content=b"hello!")


def test_chunk_id_is_document_id_and_position():
    assert chunk_id("abc", 3) == "abc:3"


def test_passages_are_numbered_with_source_offsets_and_mode():
    out = format_passages(
        [_chunk(1, "SHAP is additive.", start=10)], mode="dense", max_tokens=1500
    ).text

    assert "mode: dense" in out
    assert "[1] notes.md (chars 10-27)" in out
    assert "SHAP is additive." in out


def test_empty_result_says_no_passages_were_found():
    out = format_passages([], mode="dense", max_tokens=1500).text

    assert "no passages" in out.lower()


def test_output_never_exceeds_the_character_budget():
    chunks = [_chunk(i, "x" * 500, start=i * 500) for i in range(20)]

    out = format_passages(chunks, mode="dense", max_tokens=300).text

    assert len(out) <= 1200
    assert "[1]" in out
    assert "omitted" in out


def test_a_single_oversized_passage_is_cut_to_the_budget():
    out = format_passages([_chunk(1, "y" * 5000)], mode="dense", max_tokens=200).text

    assert len(out) <= 800
    assert "[1]" in out
