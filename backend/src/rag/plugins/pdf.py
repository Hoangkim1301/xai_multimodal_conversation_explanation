"""PDF parser hook. The real parser (VLM page rendering, ticket #248) replaces the stub below.

Until then a PDF upload is accepted by validation, and its job or estimate fails with a clear
"not available" message. Nothing else changes when the parser lands: ``service.pdf_parser()``
is the only place that picks the implementation.
"""

from src.rag.core.ingest import CancelCheck, ParserUnavailable, ProgressFn

PDF_UNAVAILABLE = (
    "PDF parsing is not available in this build yet (ticket #248). "
    "Upload a .md or .txt file instead."
)


class UnavailablePdfParser:
    """Satisfies ``core.ingest.PdfParser`` by refusing every PDF with ``ParserUnavailable``."""

    def page_count(self, content: bytes) -> int:
        raise ParserUnavailable(PDF_UNAVAILABLE)

    def parse(
        self, content: bytes, *, progress: ProgressFn | None, cancel: CancelCheck | None
    ) -> str:
        raise ParserUnavailable(PDF_UNAVAILABLE)
