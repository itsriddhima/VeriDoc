"""Source-agnostic text chunking service with page-aware PDF support."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from app.core.config import settings
from app.services.pdf_extractor import ExtractedPage


@dataclass(frozen=True)
class TextChunk:
    """A single text passage chunk with source identity and optional location metadata."""

    source_type: str
    source_id: str
    chunk_index: int
    text: str
    locator_type: str | None = None
    locator: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source_type, str) or not self.source_type.strip():
            raise ValueError("source_type cannot be empty.")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id cannot be empty.")
        if (
            isinstance(self.chunk_index, bool)
            or not isinstance(self.chunk_index, int)
            or self.chunk_index < 0
        ):
            raise ValueError("chunk_index must be a non-negative integer.")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string.")
        if self.locator_type is not None and (
            not isinstance(self.locator_type, str) or not self.locator_type.strip()
        ):
            raise ValueError("locator_type must be a non-empty string or None.")
        if self.locator is not None and not isinstance(self.locator, dict):
            raise ValueError("locator must be a dict or None.")

    @property
    def document_id(self) -> str | None:
        """Return the document ID when this chunk originates from a PDF source."""
        return self.source_id if self.source_type == "pdf" else None

    @property
    def page_number(self) -> int | None:
        """Return the 1-based page number when present in locator metadata."""
        if not isinstance(self.locator, dict):
            return None
        page = self.locator.get("page_number")
        if isinstance(page, bool) or not isinstance(page, int):
            return None
        return page


class TextChunker:
    """Split extracted source text into overlapping chunks."""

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
        """Chunk extracted PDF pages independently without crossing page boundaries."""
        if not document_id or not document_id.strip():
            raise ValueError("document_id cannot be empty.")

        chunks: list[TextChunk] = []
        for page in pages:
            if page.page_number < 1:
                raise ValueError("page_number must be >= 1.")
            if not page.text or not page.text.strip():
                continue

            chunks.extend(
                self.chunk_text(
                    source_type="pdf",
                    source_id=document_id,
                    text=page.text,
                    locator_type="page",
                    locator={"page_number": page.page_number},
                    start_index=len(chunks),
                )
            )

        return chunks

    def chunk_text(
        self,
        source_type: str,
        source_id: str,
        text: str,
        locator_type: str | None = None,
        locator: dict[str, Any] | None = None,
        start_index: int = 0,
    ) -> list[TextChunk]:
        """Chunk a single text block with generic source identity and optional locator."""
        if not isinstance(source_type, str) or not source_type.strip():
            raise ValueError("source_type cannot be empty.")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id cannot be empty.")
        if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
            raise ValueError("start_index must be a non-negative integer.")
        if not text or not text.strip():
            return []

        chunks: list[TextChunk] = []
        for offset, passage in enumerate(self._split_text(text)):
            chunks.append(
                TextChunk(
                    source_type=source_type,
                    source_id=source_id,
                    chunk_index=start_index + offset,
                    text=passage,
                    locator_type=locator_type,
                    locator=dict(locator) if locator is not None else None,
                )
            )
        return chunks

    def _split_text(self, text: str) -> list[str]:
        """Split a single text block into overlapping passages."""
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

            start = self._find_next_start(text, start, end)

        return passages

    def _find_next_start(self, text: str, start: int, end: int) -> int:
        """Compute the next chunk start without beginning in the middle of a word."""
        if end >= len(text):
            return len(text)

        next_start = max(start + 1, end - self.chunk_overlap)
        if text[next_start].isspace() or text[next_start - 1].isspace():
            return next_start

        word_start = next_start
        while word_start > start + 1 and not text[word_start - 1].isspace():
            word_start -= 1
        if text[word_start - 1].isspace():
            return word_start

        word_end = next_start
        while word_end < end and not text[word_end].isspace():
            word_end += 1
        return word_end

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
