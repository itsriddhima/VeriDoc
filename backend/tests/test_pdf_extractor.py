
"""Tests for VeriDoc's PDF extraction service."""

from io import BytesIO

import pymupdf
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


def _create_prose_and_table_pdf() -> bytes:
    """Create an in-memory PDF containing a heading, prose, and a bordered table."""
    doc = pymupdf.open()
    try:
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), "1. Revenue Summary", fontsize=14)
        page.insert_text(
            (72, 100),
            "Quarterly segment revenue is reported below.",
            fontsize=11,
        )
        page.insert_text((72, 136), "Table 1: Segment Revenue", fontsize=12)

        # Draw a bordered 3x3 table so PyMuPDF find_tables() detects cells reliably.
        xs = [72, 252, 372, 492]
        ys = [150, 180, 210, 240]
        for x in xs:
            page.draw_line((x, ys[0]), (x, ys[-1]))
        for y in ys:
            page.draw_line((xs[0], y), (xs[-1], y))

        cells = [
            ["Segment", "FY2025 ($M)", "FY2026 ($M)"],
            ["Cloud", "120.5", "145.0"],
            ["Services", "64.4", "65.6"],
        ]
        for r_idx, row in enumerate(cells):
            for c_idx, value in enumerate(row):
                page.insert_text(
                    (xs[c_idx] + 8, ys[r_idx] + 20),
                    value,
                    fontsize=10,
                )

        return doc.tobytes()
    finally:
        doc.close()


def test_prose_and_structured_table_extraction():
    pdf_bytes = _create_prose_and_table_pdf()

    pages = extract_pdf_pages(pdf_bytes)

    assert len(pages) == 1
    page = pages[0]
    assert page.page_number == 1
    assert "Quarterly segment revenue is reported below." in page.text
    assert len(page.tables) == 1

    table = page.tables[0]
    assert table.headers == ("Segment", "FY2025 ($M)", "FY2026 ($M)")
    assert table.rows == (
        ("Cloud", "120.5", "145.0"),
        ("Services", "64.4", "65.6"),
    )
    assert table.bbox is not None
    assert len(table.bbox) == 4
    assert table.title == "Table 1: Segment Revenue"
    assert table.unit_hint == "$M"

    structured = table.to_structured_lines()
    assert any("Segment: Cloud" in line and "FY2026 ($M): 145.0" in line for line in structured)
    assert any("Segment: Services" in line and "FY2025 ($M): 64.4" in line for line in structured)
