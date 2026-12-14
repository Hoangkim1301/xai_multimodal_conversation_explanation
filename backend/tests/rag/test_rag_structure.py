"""Pure structure helpers: section depth from numbers, heading normalisation, font-size headings."""

from src.rag.core.structure import (
    PdfLine,
    markdown_from_pdf_pages,
    normalize_headings,
    section_depth,
)


def test_depth_comes_from_the_section_number():
    assert section_depth("4 Method") == 1
    assert section_depth("4.2 DeepLIFT") == 2
    assert section_depth("5.1.2 Explaining linear models") == 3
    assert section_depth("A.1 Proofs") == 2


def test_unnumbered_or_year_like_headings_have_no_number_depth():
    assert section_depth("Abstract") is None
    assert section_depth("A Survey of methods") is None
    assert section_depth("2024 Survey of explainers") is None
    assert section_depth("") is None


def test_normalize_sets_numbered_heading_levels_from_their_numbers():
    markdown = "# Paper\n\n## 1 Introduction\n\ntext\n\n### 2.1 Explainers\n\n## 2.2 Results\n"

    lines = normalize_headings(markdown).split("\n")

    assert "# Paper" in lines
    assert "# 1 Introduction" in lines
    assert "## 2.1 Explainers" in lines
    assert "## 2.2 Results" in lines


def test_unnumbered_headings_keep_their_markdown_level():
    assert "### Notes" in normalize_headings("### Notes").split("\n")


def test_lines_inside_code_fences_are_not_headings():
    markdown = "```\n### 2.1 not a heading\n```\n"

    assert normalize_headings(markdown) == markdown


def test_normalize_is_idempotent():
    once = normalize_headings("### 4.2 DeepLIFT\n\n# 4 Method")

    assert normalize_headings(once) == once


def _line(text, size, gap=None):
    return PdfLine(text=text, size=size, gap_before=gap)


def test_large_lines_become_headings_with_levels_ranked_by_font_size():
    page = [
        _line("Structured Paper", 20),
        _line("A short body line about the method.", 11, gap=2),
        _line("1 Introduction", 16, gap=12),
        _line("Body text under the introduction.", 11, gap=12),
        _line("2.1 Explainers", 13, gap=12),
        _line("Body text under the explainers.", 11, gap=12),
    ]

    markdown = markdown_from_pdf_pages([page])

    assert markdown.split("\n\n") == [
        "# Structured Paper",
        "A short body line about the method.",
        "## 1 Introduction",
        "Body text under the introduction.",
        "### 2.1 Explainers",
        "Body text under the explainers.",
    ]


def test_lines_of_one_paragraph_are_joined_and_a_large_gap_starts_a_new_paragraph():
    page = [
        _line("SHAP attributes each", 11, gap=2),
        _line("prediction to its features.", 11, gap=2),
        _line("A new paragraph.", 11, gap=14),
    ]

    assert markdown_from_pdf_pages([page]) == (
        "SHAP attributes each prediction to its features.\n\nA new paragraph."
    )


def test_a_page_break_always_starts_a_new_paragraph_and_pages_join_in_order():
    first = [_line("first page ends mid", 11), _line("sentence", 11, gap=2)]
    second = [_line("second page continues", 11, gap=None)]

    assert markdown_from_pdf_pages([first, second]) == (
        "first page ends mid sentence\n\nsecond page continues"
    )


def test_a_long_large_line_is_not_a_heading():
    long_line = ("word " * 40).strip()
    body = "b" * 120
    page = [_line(long_line, 16), _line(body, 11, gap=12), _line(body, 11, gap=12)]

    assert not markdown_from_pdf_pages([page]).startswith("#")


def test_no_lines_gives_empty_markdown():
    assert markdown_from_pdf_pages([[]]) == ""
