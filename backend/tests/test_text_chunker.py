"""Unit tests for page-aware PDF text chunking."""

import pytest

from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunker


def test_chunks_preserve_document_page_and_index_metadata():
    """Each chunk preserves document_id, page_number, and sequential chunk_index."""
    pages = [
        ExtractedPage(page_number=1, text="Page one content. " * 6),
        ExtractedPage(page_number=2, text="Page two content."),
    ]
    chunker = TextChunker(chunk_size=50, chunk_overlap=10)

    chunks = chunker.chunk_pages(document_id="doc-123", pages=pages)

    assert len(chunks) >= 3
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.document_id == "doc-123" for chunk in chunks)
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert chunks[-1].page_number == 2
    assert chunks[-1].text == "Page two content."


def test_chunks_never_combine_text_across_pages():
    """Text from different pages must never be merged into the same chunk."""
    pages = [
        ExtractedPage(page_number=1, text="Alpha from page one."),
        ExtractedPage(page_number=2, text="Beta from page two."),
    ]
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)

    chunks = chunker.chunk_pages(document_id="doc-1", pages=pages)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].text == "Alpha from page one."
    assert "Beta" not in chunks[0].text
    assert chunks[1].page_number == 2
    assert chunks[1].text == "Beta from page two."
    assert "Alpha" not in chunks[1].text


def test_skips_blank_pages_and_preserves_original_text():
    """Blank pages are skipped and original casing/punctuation are preserved."""
    original = "Exact Case, Punctuation! And 42.5% numbers."
    pages = [
        ExtractedPage(page_number=1, text="   \n\t "),
        ExtractedPage(page_number=2, text=original),
    ]
    chunker = TextChunker(chunk_size=200, chunk_overlap=20)

    chunks = chunker.chunk_pages(document_id="doc-2", pages=pages)

    assert len(chunks) == 1
    assert chunks[0].page_number == 2
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == original


def test_overlap_carries_context_between_adjacent_chunks():
    """Consecutive chunks on a long page overlap within the configured window."""
    text = " ".join(f"word{i}" for i in range(40))
    chunker = TextChunker(chunk_size=60, chunk_overlap=20)

    chunks = chunker.chunk_pages(
        document_id="doc-overlap",
        pages=[ExtractedPage(page_number=1, text=text)],
    )

    assert len(chunks) > 1
    for prev_chunk, next_chunk in zip(chunks, chunks[1:]):
        prev_words = set(prev_chunk.text.split())
        next_words = set(next_chunk.text.split())
        assert prev_words & next_words


def test_rejects_invalid_chunker_configuration_and_inputs():
    """Invalid chunk sizes, overlaps, or empty document_id raise ValueError."""
    with pytest.raises(ValueError):
        TextChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=-1)
    with pytest.raises(ValueError):
        TextChunker(chunk_size=100, chunk_overlap=100)

    chunker = TextChunker(chunk_size=100, chunk_overlap=10)
    with pytest.raises(ValueError):
        chunker.chunk_pages(document_id="  ", pages=[])
