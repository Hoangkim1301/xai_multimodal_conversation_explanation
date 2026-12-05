"""Fixed-size chunker (the baseline). Header-aware chunking comes later (#248)."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.core.types import Span


class FixedChunker:
    """Recursive character splitting. Each span keeps its character offsets in the source."""

    def __init__(self, *, chunk_size: int, chunk_overlap: int) -> None:
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def split(self, text: str) -> list[Span]:
        spans = []
        for document in self._splitter.create_documents([text]):
            start = int(document.metadata["start_index"])
            spans.append(
                Span(
                    text=document.page_content, start=start, end=start + len(document.page_content)
                )
            )
        return spans
