
"""Tests for VeriDoc's PDF extraction service."""

from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.services.pdf_extractor import (
    ExtractedPage,
    PDFExtractionError,
    extract_pdf_pages,
)


def create_pdf(page_count: int = 1, password: str | None = None) -> bytes:
    """Create a PDF in memory for testing."""

    writer = PdfWriter()

    for _ in range(page_count):
        writer.add_blank_page(width=612, height=792)

    if password:
        writer.encrypt(password)

    output = BytesIO()
    writer.write(output)

    return output.getvalue()


def test_empty_pdf_input_is_rejected():
    with pytest.raises(PDFExtractionError, match="empty"):
        extract_pdf_pages(b"")


def test_invalid_pdf_is_rejected():
    with pytest.raises(PDFExtractionError, match="valid PDF"):
        extract_pdf_pages(b"This is not a PDF")


def test_blank_pages_are_preserved():
    pdf_bytes = create_pdf(page_count=2)

    pages = extract_pdf_pages(pdf_bytes)

    assert len(pages) == 2
    assert pages[0] == ExtractedPage(page_number=1, text="")
    assert pages[1] == ExtractedPage(page_number=2, text="")


def test_encrypted_pdf_is_rejected():
    pdf_bytes = create_pdf(page_count=1, password="test-password")

    with pytest.raises(PDFExtractionError, match="Encrypted PDFs"):
        extract_pdf_pages(pdf_bytes)
