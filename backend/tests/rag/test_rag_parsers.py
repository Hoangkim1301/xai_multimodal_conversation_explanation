"""PDF parsers: the VLM parser (fake model), the pdfplumber text-layer parser, and the refusals."""

import threading

import pytest
from structure_fakes import FIXTURE_PDF, BrokenVlm, FakeVlm

from src.rag.core.ingest import IngestCancelled
from src.rag.plugins.parsers import PdfplumberParser, VlmParser, strip_code_fence

PDF = FIXTURE_PDF.read_bytes()


def test_vlm_pages_are_joined_in_page_order_even_when_parsed_in_parallel():
    parser = VlmParser(llm=FakeVlm(delay_s=0.02), concurrency=4)

    markdown = parser.parse("paper.pdf", PDF)

    first = markdown.index("Structured Sample Paper")
    second = markdown.index("LIME fits")
    third = markdown.index("held-out split has 200")
    fourth = markdown.index("3 Conclusion")
    assert first < second < third < fourth


def test_concurrency_limit_caps_the_pages_in_flight():
    vlm = FakeVlm(delay_s=0.05)

    VlmParser(llm=vlm, concurrency=2).parse("paper.pdf", PDF)

    assert vlm.calls == 4
    assert vlm.max_in_flight <= 2


def test_a_code_fence_around_a_vlm_reply_is_removed():
    assert strip_code_fence("```markdown\n# Title\n\nBody\n```") == "# Title\n\nBody"
    assert strip_code_fence("# Title\n\nBody") == "# Title\n\nBody"


def test_a_failing_page_fails_the_whole_parse_instead_of_dropping_the_page():
    with pytest.raises(RuntimeError, match="endpoint refused"):
        VlmParser(llm=BrokenVlm(), concurrency=2).parse("paper.pdf", PDF)


def test_a_file_that_is_not_a_pdf_is_refused_by_both_parsers():
    with pytest.raises(ValueError, match="not a PDF"):
        PdfplumberParser().parse("paper.pdf", b"plain text, not a pdf")
    with pytest.raises(ValueError, match="not a PDF"):
        VlmParser(llm=FakeVlm(), concurrency=1).parse("paper.pdf", b"plain text")


def test_pdfplumber_reads_the_text_layer_and_guesses_headings_from_font_size():
    markdown = PdfplumberParser().parse("paper.pdf", PDF)

    lines = markdown.split("\n")
    assert "# Structured Sample Paper" in lines
    assert "2.1 Explainers" in " ".join(lines)
    assert any(line.startswith("#") and "2.1 Explainers" in line for line in lines)
    assert any(line.startswith("#") and "2.2 Results" in line for line in lines)
    assert "LIME fits a local linear surrogate around one instance." in markdown
    assert "Table 1: Accuracy by model on the sample task." in markdown


def test_pdfplumber_keeps_each_page_text_once_and_in_order():
    markdown = PdfplumberParser().parse("paper.pdf", PDF)

    assert markdown.count("Explainers make the model easier to audit.") == 1
    assert markdown.index("SHAP attributes") < markdown.index("Explainers make")


def test_each_parsed_page_reports_progress_and_the_last_report_is_the_total():
    events = []

    VlmParser(llm=FakeVlm(), concurrency=2).parse("paper.pdf", PDF, progress=events.append)

    parsing = [e for e in events if e.stage == "parsing"]
    assert parsing[0].pages_done == 0
    assert parsing[-1].pages_done == 4
    assert {e.pages_total for e in parsing} == {4}


def test_pdfplumber_reports_progress_per_page_too():
    events = []

    PdfplumberParser().parse("paper.pdf", PDF, progress=events.append)

    assert [e.pages_done for e in events if e.stage == "parsing"] == [0, 1, 2, 3, 4]


def test_a_cancel_before_the_first_page_stops_the_vlm_without_calls():
    vlm = FakeVlm()

    with pytest.raises(IngestCancelled):
        VlmParser(llm=vlm, concurrency=2).parse("paper.pdf", PDF, cancel=lambda: True)

    assert vlm.calls == 0


def test_a_cancel_mid_parse_stops_before_all_pages_are_done():
    vlm = FakeVlm(delay_s=0.02)
    cancelled = threading.Event()

    def cancel():
        if vlm.calls >= 1:
            cancelled.set()
        return cancelled.is_set()

    with pytest.raises(IngestCancelled):
        VlmParser(llm=vlm, concurrency=1).parse("paper.pdf", PDF, cancel=cancel)

    assert vlm.calls < 4


def test_pdfplumber_honours_cancel_per_page():
    with pytest.raises(IngestCancelled):
        PdfplumberParser().parse("paper.pdf", PDF, cancel=lambda: True)


def test_a_corrupt_pdf_is_a_clear_value_error_not_a_library_traceback():
    broken = b"%PDF-1.4\nthis is not a pdf body"

    with pytest.raises(ValueError, match="not a readable PDF"):
        PdfplumberParser().parse("paper.pdf", broken)
    with pytest.raises(ValueError, match="not a readable PDF"):
        PdfplumberParser().page_count(broken)
