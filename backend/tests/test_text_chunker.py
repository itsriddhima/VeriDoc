"""Unit tests for page-aware PDF text chunking."""

import pytest

from app.services.pdf_extractor import ExtractedPage
from app.services.text_chunker import TextChunk, TextChunker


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
    assert all(chunk.source_type == "pdf" for chunk in chunks)
    assert all(chunk.source_id == "doc-123" for chunk in chunks)
    assert all(chunk.document_id == "doc-123" for chunk in chunks)
    assert all(chunk.locator_type == "page" for chunk in chunks)
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert chunks[-1].page_number == 2
    assert chunks[-1].locator == {"page_number": 2}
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


def test_chunk_text_supports_web_image_and_locatorless_sources():
    """Generic chunk_text supports web, image, and plain text without PDF page numbers."""
    chunker = TextChunker(chunk_size=40, chunk_overlap=10)

    web_chunks = chunker.chunk_text(
        source_type="web",
        source_id="web-1",
        text="Web article sentence one. Web article sentence two.",
        locator_type="url",
        locator={"url": "https://example.com/research"},
    )
    assert len(web_chunks) >= 2
    assert all(c.source_type == "web" for c in web_chunks)
    assert all(c.source_id == "web-1" for c in web_chunks)
    assert all(c.document_id is None for c in web_chunks)
    assert all(c.page_number is None for c in web_chunks)
    assert all(c.locator_type == "url" for c in web_chunks)
    assert all(c.locator == {"url": "https://example.com/research"} for c in web_chunks)
    assert [c.chunk_index for c in web_chunks] == list(range(len(web_chunks)))

    image_chunks = chunker.chunk_text(
        source_type="image",
        source_id="img-1",
        text="Caption text",
        locator_type="bounding_box",
        locator={"bounding_box": [10, 20, 100, 200]},
        start_index=3,
    )
    assert len(image_chunks) == 1
    assert image_chunks[0].chunk_index == 3
    assert image_chunks[0].locator_type == "bounding_box"
    assert image_chunks[0].locator == {"bounding_box": [10, 20, 100, 200]}

    plain_chunks = chunker.chunk_text(
        source_type="text",
        source_id="txt-1",
        text="Plain note content.",
    )
    assert len(plain_chunks) == 1
    assert plain_chunks[0].locator_type is None
    assert plain_chunks[0].locator is None
    assert chunker.chunk_text(source_type="text", source_id="txt-1", text="   ") == []


def test_text_chunk_validation_rejects_invalid_fields():
    """TextChunk validates source identity, chunk_index, and locator types."""
    with pytest.raises(ValueError, match="source_type"):
        TextChunk(source_type=" ", source_id="s1", chunk_index=0, text="hi")
    with pytest.raises(ValueError, match="source_id"):
        TextChunk(source_type="web", source_id="", chunk_index=0, text="hi")
    with pytest.raises(ValueError, match="chunk_index"):
        TextChunk(source_type="web", source_id="s1", chunk_index=-1, text="hi")
    with pytest.raises(ValueError, match="locator"):
        TextChunk(source_type="web", source_id="s1", chunk_index=0, text="hi", locator="bad")  # type: ignore[arg-type]
