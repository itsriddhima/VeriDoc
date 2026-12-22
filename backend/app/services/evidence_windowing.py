"""Production evidence window construction service (window_2 evaluation candidate).

Constructs bounded, provenance-preserving 2-sentence evidence windows from
``EvidenceItem`` objects produced by retrieval. This module performs no NLI
inference, no model loading, and no verdict aggregation.

Invariants:
- Every window preserves ``parent_evidence_id``, ``source_type``, ``source_id``,
  ``chunk_index``, ``sentence_indices``, ``retrieval_score``, and original
  locator metadata.
- Window IDs are deterministic SHA-256 hashes of the window identity payload.
- Overlapping windows are explicitly flagged via ``is_overlapping=True``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Any

from app.schemas.verification import EvidenceItem
from app.services.sentence_boundaries import find_sentence_boundaries
from app.services.vector_store import RetrievedPassage


DEFAULT_MAX_WINDOWS_PER_PASSAGE = 64
WINDOW_2_STRATEGY = "window_2"

# Conservative thresholds for compact multi-line table rows emitted by pypdf
# (where each table cell wraps onto short lines instead of page-margin prose).
_TABLE_MIN_LINES = 4
_TABLE_MIN_SHORT_LINES = 3
_TABLE_SHORT_LINE_MAX_CHARS = 50
_TABLE_MAX_AVG_LINE_CHARS = 48
_TABLE_MAX_LINE_CHARS = 80

# Single-space columnar table rows emitted by pypdf when column whitespace collapses.
_SINGLE_LINE_ROW_MAX_CHARS = 120
_SINGLE_LINE_ROW_MAX_TOKENS = 14
_NUMERIC_CELL_RE = re.compile(r"(?<!\w)(?:\$\d[\d,.]*|\d+(?:\.\d+)?[%+]?)(?!\w)")
_FOOTNOTE_OR_NOTE_RE = re.compile(r"^\s*(?:\*+\s*footnote|\*|footnote\b|note\s*:)", re.IGNORECASE)
_PAGE_META_RE = re.compile(r"\b(?:confidential|page\s+\d+|effective\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec))\b", re.IGNORECASE)


@dataclass(frozen=True)
class EvidenceWindow:
    """One segmented evidence window retaining full provenance to its parent passage."""

    window_id: str
    parent_evidence_id: str
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: tuple[int, ...]
    text: str
    strategy: str
    is_overlapping: bool
    retrieval_score: float
    locator_type: str | None = None
    locator: dict[str, Any] | None = None

    def to_evidence_item(self) -> EvidenceItem:
        """Convert this window into a validated frozen ``EvidenceItem``."""
        merged_locator: dict[str, Any] = dict(self.locator) if self.locator else {}
        merged_locator.update(
            {
                "window_id": self.window_id,
                "parent_evidence_id": self.parent_evidence_id,
                "sentence_indices": list(self.sentence_indices),
                "strategy": self.strategy,
                "is_overlapping": self.is_overlapping,
            }
        )
        passage = RetrievedPassage(
            text=self.text,
            source_type=self.source_type,
            source_id=self.source_id,
            chunk_index=self.chunk_index,
            score=self.retrieval_score,
            locator_type=self.locator_type or "evidence_window",
            locator=merged_locator,
        )
        return EvidenceItem.from_retrieved_passage(passage)


def _compute_window_id(
    *,
    parent_evidence_id: str,
    strategy: str,
    sentence_indices: tuple[int, ...],
    text: str,
) -> str:
    payload = {
        "v": 1,
        # Canonical hash key shared with benchmarks/scripts/evidence_granularity.py
        # (M1.4/M1.5/M1.6.2 artifacts persist window IDs derived from this key).
        "original_evidence_id": parent_evidence_id,
        "strategy": strategy,
        "sentence_indices": list(sentence_indices),
        "text": text,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"win1_{digest[:24]}"


def _is_single_line_table_row(line: str) -> bool:
    """Return True if a single extracted line resembles a table data row.

    Supports pipe-delimited, tab-delimited, multi-space aligned, and
    single-space numeric/columnar rows emitted by pypdf when column gaps
    collapse.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2:
        return True
    if "\t" in stripped:
        return True
    if re.search(r"\S {2,}\S", stripped):
        return True

    if len(stripped) > _SINGLE_LINE_ROW_MAX_CHARS:
        return False
    if stripped.endswith((".", "!", "?")):
        return False
    if _FOOTNOTE_OR_NOTE_RE.match(stripped) or _PAGE_META_RE.search(stripped):
        return False

    tokens = stripped.split()
    if len(tokens) < 4 or len(tokens) > _SINGLE_LINE_ROW_MAX_TOKENS:
        return False

    numeric_hits = _NUMERIC_CELL_RE.findall(stripped)
    has_currency_or_pct = any("$" in hit or "%" in hit for hit in numeric_hits)
    return len(numeric_hits) >= 3 or (has_currency_or_pct and len(numeric_hits) >= 2)


def _split_embedded_table_rows(segments: list[str]) -> list[str]:
    """Split multi-line segments containing 2+ single-line table rows.

    Keeps header lines before the first row as one header segment, each table
    row as its own segment, and trailing footnote/prose lines separately.
    Ordinary prose and multi-line Northstar-style cell blocks are untouched.
    """
    result: list[str] = []
    for segment in segments:
        if "\n" not in segment:
            result.append(segment)
            continue

        lines = [line.strip() for line in segment.splitlines() if line.strip()]
        row_indices = [i for i, line in enumerate(lines) if _is_single_line_table_row(line)]
        if len(row_indices) < 2:
            result.append(segment)
            continue

        first_row = row_indices[0]
        last_row = row_indices[-1]
        if first_row > 0:
            header_text = "\n".join(lines[:first_row])
            if header_text.strip():
                result.append(header_text)

        row_set = set(row_indices)
        idx = first_row
        while idx <= last_row:
            if idx in row_set:
                # Include immediate continuation lines (wrapped cell values) until
                # the next row line.
                end = idx + 1
                while end <= last_row and end not in row_set:
                    end += 1
                if end == idx + 1:
                    result.append(lines[idx])
                else:
                    result.append("\n".join(lines[idx:end]))
                idx = end
            else:
                idx += 1

        if last_row + 1 < len(lines):
            tail_text = "\n".join(lines[last_row + 1 :])
            if tail_text.strip():
                result.append(tail_text)

    return result


def segment_sentences(text: str) -> tuple[str, ...]:
    """Deterministically segment a passage into non-empty sentence spans."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Passage text must be a non-empty, non-whitespace string.")

    boundaries = find_sentence_boundaries(text)

    if not boundaries:
        segmented = _split_embedded_table_rows([text])
        return tuple(segmented) if segmented else (text,)

    sentences: list[str] = []
    cursor = 0
    for punct_end, next_start in boundaries:
        segment = text[cursor:punct_end]
        if segment.strip():
            sentences.append(segment)
        cursor = next_start

    tail = text[cursor:]
    if tail.strip():
        sentences.append(tail)

    sentences = _split_embedded_table_rows(sentences)
    return tuple(sentences) if sentences else (text,)


def _is_table_row_segment(segment: str) -> bool:
    """Return True if a segmented span resembles an extracted table row.

    Detects:
    - Explicit delimited rows (2+ pipe characters or tab delimiters).
    - Single-line multi-space column-aligned rows.
    - Single-line numeric/columnar rows emitted by pypdf.
    - Compact multi-line cell blocks emitted by pypdf (4+ lines with at least
      3 short lines <= 50 chars, average line length <= 48, max <= 80).
    """
    stripped = segment.strip()
    if not stripped:
        return False
    if stripped.count("|") >= 2:
        return True
    if "\t" in stripped:
        return True
    if "\n" not in stripped and (
        re.search(r"\S {2,}\S", stripped) or _is_single_line_table_row(stripped)
    ):
        return True

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines and _is_single_line_table_row(lines[0]):
        return True
    if len(lines) >= _TABLE_MIN_LINES:
        max_len = max(len(line) for line in lines)
        avg_len = sum(len(line) for line in lines) / len(lines)
        short_lines = sum(
            1 for line in lines if len(line) <= _TABLE_SHORT_LINE_MAX_CHARS
        )
        if (
            short_lines >= _TABLE_MIN_SHORT_LINES
            and avg_len <= _TABLE_MAX_AVG_LINE_CHARS
            and max_len <= _TABLE_MAX_LINE_CHARS
        ):
            return True
    return False


def _is_table_header_segment(segment: str) -> bool:
    """Return True if a segment before single-line table rows looks like column headers."""
    stripped = segment.strip()
    if not stripped or stripped.endswith((".", "!", "?")):
        return False
    if _FOOTNOTE_OR_NOTE_RE.match(stripped) or _PAGE_META_RE.search(stripped):
        return False
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not lines or len(lines) > 4:
        return False
    return all(len(line) <= _SINGLE_LINE_ROW_MAX_CHARS for line in lines)


def _make_window(
    *,
    evidence: EvidenceItem,
    sentence_indices: tuple[int, ...],
    text: str,
    is_overlapping: bool,
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=_compute_window_id(
            parent_evidence_id=evidence.evidence_id,
            strategy=WINDOW_2_STRATEGY,
            sentence_indices=sentence_indices,
            text=text,
        ),
        parent_evidence_id=evidence.evidence_id,
        source_type=evidence.source_type,
        source_id=evidence.source_id,
        chunk_index=evidence.chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        strategy=WINDOW_2_STRATEGY,
        is_overlapping=is_overlapping,
        retrieval_score=evidence.retrieval_score,
        locator_type=evidence.locator_type,
        locator=dict(evidence.locator) if evidence.locator is not None else None,
    )


def build_window_2_windows(
    evidence: EvidenceItem,
    *,
    max_windows: int = DEFAULT_MAX_WINDOWS_PER_PASSAGE,
) -> tuple[EvidenceWindow, ...]:
    """Construct bounded 2-sentence sliding windows from an ``EvidenceItem``."""
    if not isinstance(evidence, EvidenceItem):
        raise ValueError(
            f"evidence must be an EvidenceItem, got {type(evidence).__name__}."
        )
    if isinstance(max_windows, bool) or not isinstance(max_windows, int) or max_windows <= 0:
        raise ValueError(
            f"max_windows must be a positive integer, got {max_windows!r}."
        )

    sentences = segment_sentences(evidence.text)
    count = len(sentences)
    window_size = 2

    if count == 1:
        return (
            _make_window(
                evidence=evidence,
                sentence_indices=(0,),
                text=evidence.text,
                is_overlapping=False,
            ),
        )

    table_flags = tuple(_is_table_row_segment(s) for s in sentences)
    if not any(table_flags):
        if count <= window_size:
            return (
                _make_window(
                    evidence=evidence,
                    sentence_indices=tuple(range(count)),
                    text=evidence.text,
                    is_overlapping=False,
                ),
            )

        total_windows = count - window_size + 1
        if total_windows > max_windows:
            raise ValueError(
                f"Passage {evidence.evidence_id!r} produced {total_windows} window_2 windows, "
                f"exceeding max_windows={max_windows}."
            )

        windows: list[EvidenceWindow] = []
        for start in range(total_windows):
            end = start + window_size
            indices = tuple(range(start, end))
            joined = " ".join(s.strip() for s in sentences[start:end])
            windows.append(
                _make_window(
                    evidence=evidence,
                    sentence_indices=indices,
                    text=joined,
                    is_overlapping=True,
                )
            )
        return tuple(windows)

    # Table-aware path: keep each table row isolated as an independent window
    # (carrying its column header when a single-line header immediately precedes
    # a single-space columnar table) and apply standard window_2 sliding only
    # within contiguous prose runs.
    planned: list[tuple[tuple[int, ...], str, bool]] = []
    idx = 0
    while idx < count:
        if table_flags[idx]:
            row_text = sentences[idx].strip()
            # Associate an immediately preceding table header with each row of a
            # contiguous single-line numeric/columnar table run so values retain
            # column semantics without mixing adjacent rows.
            if (
                idx > 0
                and not table_flags[idx - 1]
                and _is_table_header_segment(sentences[idx - 1])
                and _is_single_line_table_row(sentences[idx].splitlines()[0])
            ):
                header_text = sentences[idx - 1].strip()
                # Remove the standalone header-only window if it was just emitted
                # as a single non-overlapping prose segment.
                if planned and planned[-1] == ((idx - 1,), header_text, False):
                    planned.pop()
                active_header: str | None = header_text
            else:
                active_header = None

            if active_header is not None:
                while idx < count and table_flags[idx]:
                    planned.append(((idx,), f"{active_header}\n{sentences[idx].strip()}", False))
                    idx += 1
            else:
                planned.append(((idx,), row_text, False))
                idx += 1
            continue

        run_start = idx
        while idx < count and not table_flags[idx]:
            idx += 1
        run_len = idx - run_start
        if run_len <= window_size:
            indices = tuple(range(run_start, idx))
            joined = " ".join(s.strip() for s in sentences[run_start:idx])
            planned.append((indices, joined, False))
        else:
            for start in range(run_start, idx - window_size + 1):
                end = start + window_size
                indices = tuple(range(start, end))
                joined = " ".join(s.strip() for s in sentences[start:end])
                planned.append((indices, joined, True))

    if len(planned) > max_windows:
        raise ValueError(
            f"Passage {evidence.evidence_id!r} produced {len(planned)} window_2 windows, "
            f"exceeding max_windows={max_windows}."
        )

    return tuple(
        _make_window(
            evidence=evidence,
            sentence_indices=indices,
            text=text,
            is_overlapping=is_overlapping,
        )
        for indices, text, is_overlapping in planned
    )
