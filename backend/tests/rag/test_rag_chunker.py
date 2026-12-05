"""Fixed-size chunker: every span maps back to the exact source text for citations."""

from src.rag.plugins.chunking import FixedChunker

SENTENCE = "SHAP assigns each feature an additive importance value for one prediction. "


def test_short_text_is_one_span_with_its_offsets():
    text = "LIME fits a local surrogate."

    [span] = FixedChunker(chunk_size=200, chunk_overlap=20).split(text)

    assert span.text == text
    assert (span.start, span.end) == (0, len(text))


def test_long_text_is_split_and_every_span_points_at_its_source_text():
    text = (SENTENCE * 30).strip()

    spans = FixedChunker(chunk_size=200, chunk_overlap=20).split(text)

    assert len(spans) > 1
    for span in spans:
        assert text[span.start : span.end] == span.text
        assert len(span.text) <= 200


def test_empty_or_blank_text_gives_no_spans():
    assert FixedChunker(chunk_size=200, chunk_overlap=20).split("   \n ") == []
