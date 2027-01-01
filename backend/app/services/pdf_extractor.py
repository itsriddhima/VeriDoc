"""Structure-aware PDF text and table extraction using PyMuPDF (with pypdf validation).

Extracts page-aware text, detects section headings, strips repeated running
headers/footers across pages, and converts detected PDF tables into
header-bound row representations preserving:
- table title / preceding heading (when present)
- column headers
- row headers
- cell values and units
- page number

This fixes the major failure mode of raw ``pypdf`` extraction, which flattened
tables into unaligned number lists (e.g. ``Professional Services Revenue 64.4 65.6 61.1``)
and left hard intra-sentence linebreaks and running page furniture mixed into
prose.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import html
from io import BytesIO
import re

import pymupdf
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(Exception):
    """Raised when PDF text extraction cannot be completed."""


@dataclass
class ExtractedTable:
    """Structured table extracted from a single PDF page."""

    page_number: int
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    title: str | None = None
    unit_hint: str | None = None
    bbox: tuple[float, float, float, float] | None = None

    def to_structured_lines(self) -> list[str]:
        """Render each row with explicit column-header bindings for NLI & BM25."""
        lines: list[str] = []
        prefix_parts: list[str] = []
        if self.title:
            prefix_parts.append(self.title)
        if self.unit_hint and (not self.title or self.unit_hint.lower() not in self.title.lower()):
            prefix_parts.append(f"({self.unit_hint})")
        prefix = f"[Table: {' '.join(prefix_parts)}] " if prefix_parts else ""

        norm_headers = [h.strip() for h in self.headers]
        for row in self.rows:
            pairs: list[str] = []
            for idx, cell in enumerate(row):
                val = cell.strip()
                if not val:
                    continue
                hdr = norm_headers[idx] if idx < len(norm_headers) and norm_headers[idx] else f"Col{idx+1}"
                pairs.append(f"{hdr}: {val}")
            if pairs:
                lines.append(prefix + " | ".join(pairs))
        return lines


@dataclass
class ExtractedPage:
    """Represents extracted text and structure from one PDF page."""

    page_number: int
    text: str
    tables: tuple[ExtractedTable, ...] = field(default_factory=tuple)
    headings: tuple[str, ...] = field(default_factory=tuple)
    removed_furniture: tuple[str, ...] = field(default_factory=tuple)


_HEADING_RE = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z]|Table\s+\d+(?:\.\d+)?[:.\s]|Appendix\s+[A-Z]|Note\s+\d+[:.\s]|Abstract$|Introduction$|References$|Funding$)",
)
_PAGE_NUMBER_LINE_RE = re.compile(r"(?:\bpage\s+\d+(?:\s+of\s+\d+)?|\bconfidential\b.*page\s+\d+)\s*$", re.IGNORECASE)
_UNIT_HINT_RE = re.compile(r"\(([^)]*(?:million|billion|thousand|\$|usd|eur|%|percent|kg|°[cf]|hours?|days?|weeks?|years?|share)[^)]*)\)", re.IGNORECASE)
_STRAY_AMP_ENTITY_RE = re.compile(r"\b([A-Z]{1,4}&[A-Z]{1,4});")


def _clean_cell_text(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _STRAY_AMP_ENTITY_RE.sub(r"\1", text)
    return " ".join(text.split())


def _normalize_prose_block(raw: str) -> str:
    """Join soft PDF linebreaks inside paragraphs while preserving real breaks."""
    cleaned = html.unescape(raw)
    cleaned = _STRAY_AMP_ENTITY_RE.sub(r"\1", cleaned)
    lines = [" ".join(line.split()) for line in cleaned.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    out: list[str] = []
    buf = ""
    for line in lines:
        if not buf:
            buf = line
            continue
        # Preserve separate lines for headings, bullets, footnotes, or standalone short labels
        if (
            _HEADING_RE.match(line)
            or line.startswith(("*", "•", "- ", "Footnote"))
            or _HEADING_RE.match(buf)
            or len(buf) < 42 and buf.endswith(":")
        ):
            out.append(buf)
            buf = line
            continue
        # Rejoin hyphenated word wraps (e.g., "electro-\nchemical" -> "electrochemical")
        if buf.endswith("-") and len(buf) > 2 and buf[-2].isalpha() and line[0].islower():
            buf = buf[:-1] + line
        else:
            buf = f"{buf} {line}"
    if buf:
        out.append(buf)
    return "\n".join(out)


def _rect_overlaps_any(
    rect: tuple[float, float, float, float],
    table_rects: list[tuple[float, float, float, float]],
    *,
    margin: float = 2.0,
) -> bool:
    x0, y0, x1, y1 = rect
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    for tx0, ty0, tx1, ty1 in table_rects:
        if (tx0 - margin) <= cx <= (tx1 + margin) and (ty0 - margin) <= cy <= (ty1 + margin):
            return True
    return False


def _detect_repeated_furniture(
    page_edge_lines: list[list[str]],
    *,
    total_pages: int,
) -> set[str]:
    """Identify header/footer lines repeating across >= 3 pages (or >= 50% if >= 2 pages)."""
    if total_pages < 2:
        return set()
    counts: Counter[str] = Counter()
    for lines in page_edge_lines:
        unique = {" ".join(re.sub(r"\bpage\s+\d+(?:\s+of\s+\d+)?\b", "page #", l, flags=re.I).split()).lower() for l in lines if l.strip()}
        for norm in unique:
            counts[norm] += 1
    threshold = max(2, int(total_pages * 0.5)) if total_pages <= 4 else 3
    return {norm for norm, c in counts.items() if c >= threshold}


def _normalize_furniture_key(line: str) -> str:
    return " ".join(re.sub(r"\bpage\s+\d+(?:\s+of\s+\d+)?\b", "page #", line, flags=re.I).split()).lower()


def _extract_tables_from_page(
    page: pymupdf.Page,
    page_number: int,
    preceding_heading: str | None = None,
) -> tuple[list[ExtractedTable], list[tuple[float, float, float, float]]]:
    tables: list[ExtractedTable] = []
    rects: list[tuple[float, float, float, float]] = []
    try:
        found = page.find_tables()
    except Exception:
        return tables, rects

    for tbl in getattr(found, "tables", ()):
        raw_rows = tbl.extract() or []
        cleaned_rows = [
            tuple(_clean_cell_text(cell) for cell in row)
            for row in raw_rows
            if row and any(_clean_cell_text(c) for c in row)
        ]
        if len(cleaned_rows) < 2 or max(len(r) for r in cleaned_rows) < 2:
            continue
        headers = cleaned_rows[0]
        data_rows = tuple(cleaned_rows[1:])
        bbox = tuple(float(v) for v in tbl.bbox) if getattr(tbl, "bbox", None) else None
        # Extract unit hint from header row (e.g., "($ Millions)")
        unit_hint = None
        for h in headers:
            m = _UNIT_HINT_RE.search(h)
            if m:
                unit_hint = m.group(1).strip()
                break
        if bbox is not None:
            rects.append(bbox)
        tables.append(
            ExtractedTable(
                page_number=page_number,
                headers=headers,
                rows=data_rows,
                title=preceding_heading,
                unit_hint=unit_hint,
                bbox=bbox,
            )
        )
    return tables, rects


def _extract_with_pymupdf(pdf_bytes: bytes) -> list[ExtractedPage]:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.is_encrypted:
            raise PDFExtractionError("Encrypted PDFs are not currently supported.")

        raw_pages_blocks: list[list[tuple[float, float, float, float, str]]] = []
        raw_tables_per_page: list[list[ExtractedTable]] = []
        raw_table_rects_per_page: list[list[tuple[float, float, float, float]]] = []
        edge_lines_per_page: list[list[str]] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_number = page_idx + 1
            blocks_raw = page.get_text("blocks") or []
            # Sort in top-to-bottom, left-to-right reading order
            text_blocks: list[tuple[float, float, float, float, str]] = []
            for b in blocks_raw:
                # block tuple: (x0, y0, x1, y1, text, block_no, block_type)
                if len(b) >= 7 and b[6] != 0:
                    continue
                txt = (b[4] or "").strip()
                if not txt:
                    continue
                text_blocks.append((float(b[0]), float(b[1]), float(b[2]), float(b[3]), txt))
            text_blocks.sort(key=lambda t: (round(t[1] / 6.0), t[0]))

            # Find edge lines (top 12% or bottom 12% of page) for repeated furniture detection
            page_h = float(page.rect.height) or 792.0
            edges: list[str] = []
            for _, y0, _, y1, txt in text_blocks:
                if y0 <= page_h * 0.14 or y1 >= page_h * 0.88:
                    edges.extend(line.strip() for line in txt.splitlines() if line.strip())
            edge_lines_per_page.append(edges)

            # Extract structured tables with PyMuPDF
            tables, table_rects = _extract_tables_from_page(page, page_number)
            # Attach closest preceding heading/title above each table
            for ti, tbl in enumerate(tables):
                if tbl.bbox is None:
                    continue
                ty0 = tbl.bbox[1]
                best_title = None
                best_dist = 1e9
                for _, y0, _, y1, txt in text_blocks:
                    if _rect_overlaps_any((0, y0, 1000, y1), table_rects):
                        continue
                    if y1 <= ty0 + 4.0:
                        dist = ty0 - y1
                        first_line = txt.splitlines()[0].strip()
                        if dist < best_dist and (
                            _HEADING_RE.match(first_line) or len(first_line) <= 90
                        ):
                            best_dist = dist
                            best_title = " ".join(first_line.split())
                if best_title and best_dist <= 95.0:
                    tables[ti] = ExtractedTable(
                        page_number=tbl.page_number,
                        headers=tbl.headers,
                        rows=tbl.rows,
                        title=best_title,
                        unit_hint=tbl.unit_hint,
                        bbox=tbl.bbox,
                    )

            raw_pages_blocks.append(text_blocks)
            raw_tables_per_page.append(tables)
            raw_table_rects_per_page.append(table_rects)

        repeated_furniture = _detect_repeated_furniture(
            edge_lines_per_page,
            total_pages=len(doc),
        )

        extracted_pages: list[ExtractedPage] = []
        for page_idx in range(len(doc)):
            page_number = page_idx + 1
            page_h = float(doc[page_idx].rect.height) or 792.0
            blocks = raw_pages_blocks[page_idx]
            tables = raw_tables_per_page[page_idx]
            table_rects = raw_table_rects_per_page[page_idx]

            # Build ordered stream of (y0, kind, content) items mixing prose and structured tables
            items: list[tuple[float, str, str]] = []
            headings: list[str] = []
            removed: list[str] = []

            for x0, y0, x1, y1, txt in blocks:
                if table_rects and _rect_overlaps_any((x0, y0, x1, y1), table_rects):
                    continue
                is_edge = y0 <= page_h * 0.14 or y1 >= page_h * 0.88
                kept_lines: list[str] = []
                for line in txt.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if is_edge and (
                        _normalize_furniture_key(stripped) in repeated_furniture
                        or _PAGE_NUMBER_LINE_RE.search(stripped)
                    ):
                        removed.append(stripped)
                        continue
                    kept_lines.append(stripped)
                if not kept_lines:
                    continue
                prose = _normalize_prose_block("\n".join(kept_lines))
                if not prose:
                    continue
                for line in prose.splitlines():
                    if _HEADING_RE.match(line.strip()) and len(line.strip()) <= 120:
                        headings.append(line.strip())
                items.append((y0, "prose", prose))

            for tbl in tables:
                y_pos = tbl.bbox[1] if tbl.bbox is not None else 0.0
                structured = "\n".join(tbl.to_structured_lines())
                if structured:
                    items.append((y_pos, "table", structured))

            items.sort(key=lambda t: t[0])
            page_text = "\n\n".join(content for _, _, content in items).strip()

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=page_text,
                    tables=tuple(tables),
                    headings=tuple(headings),
                    removed_furniture=tuple(removed),
                )
            )
        return extracted_pages
    finally:
        doc.close()


def extract_pdf_pages(pdf_bytes: bytes) -> list[ExtractedPage]:
    """Extract PDF text and structured tables while preserving page boundaries."""
    if not pdf_bytes:
        raise PDFExtractionError("The uploaded PDF is empty.")

    # Fast header/encryption validation via pypdf keeps consistent error contracts.
    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=True)
        if reader.is_encrypted:
            raise PDFExtractionError(
                "Encrypted PDFs are not currently supported."
            )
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

    try:
        return _extract_with_pymupdf(pdf_bytes)
    except PDFExtractionError:
        raise
    except Exception:
        # Graceful fallback to pypdf plain text if PyMuPDF fails on an unusual stream.
        fallback_pages: list[ExtractedPage] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            fallback_pages.append(ExtractedPage(page_number=page_number, text=text))
        return fallback_pages
