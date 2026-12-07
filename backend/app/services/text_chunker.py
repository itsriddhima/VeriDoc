"""Page-aware text chunking service for extracted PDF documents."""

from collections.abc import Sequence
from dataclasses import dataclass

from app.core.config import settings
from app.services.pdf_extractor import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A single text passage chunk with source document and page metadata."""

    document_id: str
    page_number: int
    chunk_index: int
    text: str


class TextChunker:
    """Split page-level extracted PDF text into overlapping chunks."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = (
            chunk_size if chunk_size is not None else settings.chunk_size
        )
        self.chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else settings.chunk_overlap
        )

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

    def chunk_pages(
        self,
        document_id: str,
        pages: Sequence[ExtractedPage],
    ) -> list[TextChunk]:
        """Chunk extracted pages independently without crossing page boundaries."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        chunks: list[TextChunk] = []
        for page in pages:
            if page.page_number < 1:
                raise ValueError("page_number must be >= 1.")
            if not page.text or not page.text.strip():
                continue

            for passage in self._split_page_text(page.text):
                chunks.append(
                    TextChunk(
                        document_id=document_id,
                        page_number=page.page_number,
                        chunk_index=len(chunks),
                        text=passage,
                    )
                )

        return chunks

    def _split_page_text(self, text: str) -> list[str]:
        """Split a single page's text into overlapping passages."""
        length = len(text)
        passages: list[str] = []
        start = 0

        while start < length:
            while start < length and text[start].isspace():
                start += 1
            if start >= length:
                break

            max_end = min(start + self.chunk_size, length)
            end = self._find_split_end(text, start, max_end, length)

            passage = text[start:end].strip()
            if passage:
                passages.append(passage)

            if end >= length:
                break

            next_start = max(start + 1, end - self.chunk_overlap)
            start = next_start

        return passages

    def _find_split_end(
        self,
        text: str,
        start: int,
        max_end: int,
        total_length: int,
    ) -> int:
        """Prefer splitting on whitespace in the latter half of the chunk window."""
        if max_end >= total_length:
            return total_length

        min_boundary = start + (self.chunk_size // 2)
        for pos in range(max_end, min_boundary, -1):
            if text[pos - 1].isspace():
                return pos

        return max_end
