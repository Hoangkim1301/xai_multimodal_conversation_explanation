"""Page markers: the stored markdown says which PDF page each offset sits on.

Parsers put ``<!-- page N -->`` before each page. Chunk offsets index the markdown with the
markers in place, the chunk text drops them, and the page range is read from the offsets.
"""

from rag_fakes import FakeEmbedder, InMemoryStore
from structure_fakes import FIXTURE_PDF, FakeVlm

from src.rag.core.ingest import ingest_bytes
from src.rag.core.pages import page_marker, page_range, strip_page_markers
from src.rag.core.types import Scope
from src.rag.plugins.chunking import StructureChunker
from src.rag.plugins.parsers import PdfplumberParser, VlmParser

MARKED = "<!-- page 1 -->\n\nAAA one\n\n<!-- page 2 -->\n\nBBB two\n\n<!-- page 3 -->\n\nCCC"


def test_a_page_marker_is_an_html_comment_line():
    assert page_marker(3) == "<!-- page 3 -->"


def test_markers_are_removed_from_chunk_text_and_other_text_is_untouched():
    assert strip_page_markers("A\n\n<!-- page 2 -->\n\nB") == "A\n\nB"
    assert strip_page_markers("no markers here\n") == "no markers here\n"


def test_an_offset_maps_to_the_page_its_text_sits_on():
    first = MARKED.index("AAA")
    second = MARKED.index("BBB")

    assert page_range(MARKED, first, first + 3) == (1, 1)
    assert page_range(MARKED, second, second + 3) == (2, 2)


def test_a_span_across_two_pages_reports_both_pages():
    start = MARKED.index("AAA")
    end = MARKED.index("BBB") + 3

    assert page_range(MARKED, start, end) == (1, 2)


def test_a_span_that_ends_at_the_next_marker_stays_on_the_earlier_page():
    start = MARKED.index("AAA")
    end = MARKED.index("<!-- page 2")

    assert page_range(MARKED, start, end) == (1, 1)


def test_a_span_that_runs_into_the_next_marker_only_counts_its_own_text():
    # The chunk ends with the page 2 marker and blank lines: its text is on page 1 only.
    start = MARKED.index("AAA")
    end = MARKED.index("BBB")

    assert page_range(MARKED, start, end) == (1, 1)


def test_markdown_without_markers_has_no_page_range():
    assert page_range("# Title\n\nsome text", 0, 4) is None


def test_pdfplumber_writes_a_marker_before_every_page_in_order():
    markdown = PdfplumberParser().parse("paper.pdf", FIXTURE_PDF.read_bytes())

    positions = [markdown.index(page_marker(n)) for n in range(1, 5)]
    assert positions == sorted(positions)
    shap = markdown.index("SHAP attributes")
    lime = markdown.index("LIME fits")
    assert page_range(markdown, shap, shap + 5) == (1, 1)
    assert page_range(markdown, lime, lime + 5) == (2, 2)


def test_vlm_pages_keep_their_markers_even_when_a_page_reply_is_empty():
    pages = {1: "# Paper\n\nfirst", 2: "", 3: "third page text", 4: "fourth"}
    parser = VlmParser(llm=FakeVlm(pages), concurrency=2)

    markdown = parser.parse("paper.pdf", FIXTURE_PDF.read_bytes())

    assert markdown.index(page_marker(1)) < markdown.index("first")
    assert markdown.index("first") < markdown.index(page_marker(2)) < markdown.index(page_marker(3))
    assert markdown.index(page_marker(3)) < markdown.index("third page text")
    assert markdown.index(page_marker(4)) < markdown.index("fourth")


def test_a_stored_chunk_has_no_marker_text_and_a_page_range_from_its_offsets():
    store = InMemoryStore()
    result = ingest_bytes(
        source="paper.pdf",
        content=FIXTURE_PDF.read_bytes(),
        scope=Scope.for_model("paper-model"),
        chunker=StructureChunker(chunk_size=1000, chunk_overlap=0),
        embedder=FakeEmbedder(),
        store=store,
        parser=PdfplumberParser(),
    )
    record = store.get(result.document_id)
    chunks = store.dense_search(FakeEmbedder().embed_query("x"), ("paper-model",), 100)

    assert chunks
    assert all("<!-- page" not in chunk.text for chunk in chunks)
    ranges = {
        chunk.chunk_id: page_range(record.markdown, chunk.start, chunk.end) for chunk in chunks
    }
    assert all(ranges.values())
    lime = next(chunk for chunk in chunks if "LIME fits" in chunk.text)
    assert ranges[lime.chunk_id][0] <= 2 <= ranges[lime.chunk_id][1]
