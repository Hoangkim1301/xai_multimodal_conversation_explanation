"""Structure chunker: section path per chunk, paragraph-aligned splits, whole tables."""

from src.rag.plugins.chunking import StructureChunker, build_chunker

FILLER = "SHAP attributes each prediction to the input features using Shapley values. "

MARKDOWN = (
    "# Structured Paper\n\n"
    "# 1 Introduction\n\n"
    "Short intro paragraph.\n\n"
    "# 2 Method\n\n"
    "## 2.1 Explainers\n\n" + "\n\n".join(FILLER * 4 for _ in range(4)) + "\n\n"
    "Table 1: Accuracy by model.\n\n"
    "| Model | Accuracy |\n"
    "|---|---|\n"
    "| SHAP | 0.91 |\n"
    "| LIME | 0.84 |\n\n"
    "## 2.2 Results\n\n"
    "Results are reported on a held-out split.\n"
)


def _chunk_size_of(span):
    prefix = f"{span.section}\n\n" if span.section else ""
    return len(prefix) + len(span.text)


def test_each_chunk_carries_the_section_path_of_its_heading():
    spans = StructureChunker(chunk_size=300, chunk_overlap=20).split(MARKDOWN)

    by_text = {span.text: span.section for span in spans}
    assert by_text["Short intro paragraph."] == "1 Introduction"
    assert by_text["Results are reported on a held-out split."] == "2 Method > 2.2 Results"
    assert any(span.section == "2 Method > 2.1 Explainers" for span in spans)


def test_every_span_is_the_exact_source_slice_at_its_offsets():
    spans = StructureChunker(chunk_size=300, chunk_overlap=20).split(MARKDOWN)

    assert len(spans) > 3
    for span in spans:
        assert MARKDOWN[span.start : span.end] == span.text


def test_a_section_that_fits_is_one_span_with_its_whole_text():
    spans = StructureChunker(chunk_size=1000, chunk_overlap=20).split(MARKDOWN)

    results = [span for span in spans if span.section == "2 Method > 2.2 Results"]
    assert len(results) == 1
    assert results[0].text == "Results are reported on a held-out split."


def test_an_oversize_section_is_split_and_every_chunk_fits_the_size_with_its_prefix():
    spans = StructureChunker(chunk_size=400, chunk_overlap=20).split(MARKDOWN)

    explainer_spans = [span for span in spans if span.section == "2 Method > 2.1 Explainers"]
    assert len(explainer_spans) > 1
    assert all(_chunk_size_of(span) <= 400 for span in spans)


def test_a_caption_stays_with_its_table_when_both_fit():
    spans = StructureChunker(chunk_size=400, chunk_overlap=20).split(MARKDOWN)

    [holder] = [span for span in spans if "| SHAP | 0.91 |" in span.text]
    assert "Table 1: Accuracy by model." in holder.text
    assert "| LIME | 0.84 |" in holder.text


def test_a_table_larger_than_the_chunk_is_split_rather_than_overflowing():
    rows = "\n".join(f"| row {i} | {i} |" for i in range(80))
    markdown = f"# 3 Big table\n\n{rows}\n"

    spans = StructureChunker(chunk_size=300, chunk_overlap=20).split(markdown)

    assert len(spans) > 1
    assert all(_chunk_size_of(span) <= 300 for span in spans)
    assert all(span.section == "3 Big table" for span in spans)


def test_text_without_headings_has_no_section_path():
    spans = StructureChunker(chunk_size=200, chunk_overlap=20).split("One.\n\nTwo.\n")

    assert [span.section for span in spans] == [""]
    assert spans[0].text == "One.\n\nTwo."


def test_blank_text_gives_no_spans():
    assert StructureChunker(chunk_size=200, chunk_overlap=20).split("  \n\n ") == []


def test_build_chunker_picks_the_named_chunker():
    assert build_chunker("structure", chunk_size=200, chunk_overlap=20).name == "structure"
    assert build_chunker("fixed", chunk_size=200, chunk_overlap=20).name == "fixed"
