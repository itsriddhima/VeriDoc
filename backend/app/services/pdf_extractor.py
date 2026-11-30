
"""PDF text extraction using pypdf."""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(Exception):
    """Raised when PDF text extraction cannot be completed."""


@dataclass
class ExtractedPage:
    """Represents extracted text from one PDF page."""

    page_number: int
    text: str


def extract_pdf_pages(pdf_bytes: bytes) -> list[ExtractedPage]:
    """Extract PDF text while preserving page boundaries."""

    if not pdf_bytes:
        raise PDFExtractionError("The uploaded PDF is empty.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=True)

        if reader.is_encrypted:
            raise PDFExtractionError(
                "Encrypted PDFs are not currently supported."
            )

        extracted_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=text.strip(),
                )
            )

        return extracted_pages

    except PDFExtractionError:
        raise

    except PdfReadError as exc:
        raise PDFExtractionError(
            "The uploaded file could not be read as a valid PDF."
        ) from exc

    except Exception as exc:
        raise PDFExtractionError(
            "An unexpected error occurred during PDF extraction."
        ) from exc
