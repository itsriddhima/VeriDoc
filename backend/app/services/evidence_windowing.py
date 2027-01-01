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

from collections.abc import Sequence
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
WINDOW_2_MERGED_OVERLAP_STRATEGY = "window_2_merged_overlap"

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
_YEAR_OR_PERIOD_TOKEN_RE = re.compile(r"\b(?:(?:19|20)\d{2}|FY\d{2,4}|Q[1-4])\b", re.IGNORECASE)
_ANCHORED_TABLE_HEADER_RE = re.compile(
    r"(?:"
    r"^\s*Table\s+\d+\b"
    r"|\(\s*in\s+(?:thousands|millions|billions|percentages)\b[^)]*\)\s*$"
    r"|^\s*(?:Year|Quarter|Three\s+Months|Six\s+Months|Nine\s+Months|Fiscal\s+Year)\s+Ended\b"
    r"|^\s*(?:As\s+of|For\s+the\s+(?:Year|Quarter|Period|Three\s+Months|Six\s+Months|Nine\s+Months))\b"
    r")",
    re.IGNORECASE,
)
_WRAP_TRAILING_CUE_RE = re.compile(
    r"(?:[,\-(]|\b(?:and|or|of|for|to|in|by|from|with|including|excluding|less|plus|per|as|at|on))\s*$",
    re.IGNORECASE,
)
_TABLE_CAPTION_PREFIX_RE = re.compile(r"^\s*\[Table:\s*([^\]]+)\]\s*", re.IGNORECASE)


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
    if "|" in stripped and _TABLE_CAPTION_PREFIX_RE.match(stripped):
        return True
    if "\t" in stripped:
        return True
    if re.search(r"\S {2,}\S", stripped):
        return True

    if len(stripped) > _SINGLE_LINE_ROW_MAX_CHARS:
        return False
    if stripped[0].islower():
        return False
    if stripped.endswith((".", "!", "?", ",", ";")):
        return False
    if _WRAP_TRAILING_CUE_RE.search(stripped):
        return False
    if _FOOTNOTE_OR_NOTE_RE.match(stripped) or _PAGE_META_RE.search(stripped):
        return False

    tokens = stripped.split()
    if len(tokens) < 4 or len(tokens) > _SINGLE_LINE_ROW_MAX_TOKENS:
        return False

    numeric_hits = _NUMERIC_CELL_RE.findall(stripped)
    trailing_numeric_tokens = sum(
        1 for tok in tokens[-3:] if _NUMERIC_CELL_RE.search(tok)
    )
    if trailing_numeric_tokens < 2:
        return False
    has_currency_or_pct = any("$" in hit or "%" in hit for hit in numeric_hits)
    return len(numeric_hits) >= 3 or (has_currency_or_pct and len(numeric_hits) >= 2)


def _has_multiple_period_tokens(line: str) -> bool:
    """Return True if a line contains two or more distinct year or period column tokens."""
    return len(_YEAR_OR_PERIOD_TOKEN_RE.findall(line)) >= 2


def _is_boundary_between_table_rows(line: str) -> bool:
    """Return True if a non-row line between table rows starts a new section or header."""
    stripped = line.strip()
    if not stripped:
        return False
    if _FOOTNOTE_OR_NOTE_RE.match(stripped) or _PAGE_META_RE.search(stripped):
        return True
    if _ANCHORED_TABLE_HEADER_RE.search(stripped) or _has_multiple_period_tokens(stripped):
        return True
    return stripped.endswith(":") and not stripped[0].islower()


def _is_wrapped_continuation_line(line: str) -> bool:
    """Return True if a line looks like a wrapped continuation of a cell description."""
    stripped = line.strip()
    if not stripped:
        return False
    if _FOOTNOTE_OR_NOTE_RE.match(stripped) or _PAGE_META_RE.search(stripped):
        return False
    if _ANCHORED_TABLE_HEADER_RE.search(stripped):
        return False
    if stripped[0].islower():
        return True
    return stripped.startswith("(") and not re.match(
        r"^\(\s*in\s+(?:thousands|millions|billions|percentages)\b",
        stripped,
        re.IGNORECASE,
    )


def _is_wrapped_prefix_for_next_row(line: str, next_row: str) -> bool:
    """Return True if a non-row line is a wrapped label prefix for the following row."""
    stripped = line.strip()
    next_stripped = next_row.strip()
    if not stripped or not next_stripped:
        return False
    if _is_boundary_between_table_rows(stripped):
        return False
    if stripped.endswith((".", "!", "?")):
        return False
    if _is_wrapped_continuation_line(next_stripped):
        return True
    return bool(_WRAP_TRAILING_CUE_RE.search(stripped))


def _is_wrapped_suffix_for_prev_row(
    prev_row: str,
    line: str,
    next_line: str | None,
) -> bool:
    """Return True if a non-row line is a wrapped continuation of the preceding row."""
    stripped = line.strip()
    if not stripped:
        return False
    if _is_boundary_between_table_rows(stripped):
        return False
    if _is_wrapped_continuation_line(stripped):
        return True
    if next_line is not None and _is_wrapped_prefix_for_next_row(stripped, next_line):
        return False
    return bool(_WRAP_TRAILING_CUE_RE.search(prev_row.strip()))


def _split_embedded_table_rows(segments: list[str]) -> list[str]:
    """Split multi-line segments containing 2+ single-line table rows.

    Keeps header lines before the first row as one header segment, each table
    row (with any wrapped prefix or continuation lines) as its own segment,
    and trailing footnote/prose lines separately. Ordinary prose and multi-line
    Northstar-style cell blocks are untouched.
    """
    result: list[str] = []
    for segment in segments:
        if "\n" not in segment:
            result.append(segment)
            continue

        lines: list[str] = []
        blank_before: list[bool] = []
        saw_blank = False
        for raw in segment.splitlines():
            stripped = raw.strip()
            if not stripped:
                if lines:
                    saw_blank = True
                continue
            lines.append(stripped)
            blank_before.append(saw_blank)
            saw_blank = False

        row_indices = [i for i, line in enumerate(lines) if _is_single_line_table_row(line)]
        if len(row_indices) < 2:
            result.append(segment)
            continue

        first_row = row_indices[0]
        last_row = row_indices[-1]

        # Pull any wrapped label prefix immediately preceding first_row into first_row
        # instead of merging it into the preceding table header.
        effective_first_row = first_row
        while (
            effective_first_row > 0
            and not blank_before[effective_first_row]
            and _is_wrapped_prefix_for_next_row(
                lines[effective_first_row - 1],
                lines[effective_first_row],
            )
        ):
            effective_first_row -= 1

        if effective_first_row > 0:
            header_text = "\n".join(lines[:effective_first_row])
            if header_text.strip():
                result.append(header_text)

        row_set = set(row_indices)
        idx = effective_first_row
        while idx <= last_row:
            if idx in row_set or idx == effective_first_row:
                # Find the primary row line (either idx itself or the first row_set
                # line after a wrapped prefix).
                row_line_idx = idx
                while row_line_idx < last_row and row_line_idx not in row_set:
                    row_line_idx += 1

                # Include immediate continuation lines (wrapped cell values) after
                # the row line until the next row, a wrapped prefix for the next
                # row, a blank line, or a new table/section boundary.
                end = row_line_idx + 1
                while end < len(lines) and end not in row_set:
                    if blank_before[end]:
                        break
                    next_line = lines[end + 1] if end + 1 in row_set else None
                    if not _is_wrapped_suffix_for_prev_row(
                        lines[end - 1],
                        lines[end],
                        next_line,
                    ):
                        break
                    end += 1
                result.append("\n".join(lines[idx:end]))
                idx = end
            else:
                next_row_idx = next((r for r in row_indices if r > idx), None)
                if next_row_idx is not None:
                    # Check if lines[idx..next_row_idx-1] form a wrapped prefix for
                    # next_row_idx (with no blank lines or boundary markers).
                    prefix_ok = all(
                        not blank_before[k + 1]
                        and _is_wrapped_prefix_for_next_row(lines[k], lines[k + 1])
                        for k in range(idx, next_row_idx)
                    )
                    if prefix_ok:
                        end = next_row_idx + 1
                        while end < len(lines) and end not in row_set:
                            if blank_before[end]:
                                break
                            following_line = lines[end + 1] if end + 1 in row_set else None
                            if not _is_wrapped_suffix_for_prev_row(
                                lines[end - 1],
                                lines[end],
                                following_line,
                            ):
                                break
                            end += 1
                        result.append("\n".join(lines[idx:end]))
                        idx = end
                        continue

                # Group consecutive non-row boundary lines (e.g., a multi-line header
                # for an adjacent table) into a single segment.
                end = idx + 1
                while end <= last_row and end not in row_set:
                    if blank_before[end]:
                        break
                    if next_row_idx is not None and end < next_row_idx and _is_wrapped_prefix_for_next_row(
                        lines[end], lines[end + 1]
                    ):
                        break
                    end += 1
                result.append("\n".join(lines[idx:end]))
                idx = end

        if idx < len(lines):
            tail_text = "\n".join(lines[idx:])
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
    if "|" in stripped and _TABLE_CAPTION_PREFIX_RE.match(stripped):
        return True
    if "\t" in stripped:
        return True
    if "\n" not in stripped and (
        re.search(r"\S {2,}\S", stripped) or _is_single_line_table_row(stripped)
    ):
        return True

    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if lines and _is_single_line_table_row(lines[0]):
        has_explicit_delimiter = any(
            line.count("|") >= 2 or "\t" in line or bool(re.search(r"\S {2,}\S", line))
            for line in lines
        )
        if len(lines) == 1 or has_explicit_delimiter or not stripped.endswith((".", "!", "?")):
            return True
    if (
        len(lines) >= 2
        and any(_is_single_line_table_row(line) for line in lines)
        and not _is_boundary_between_table_rows(lines[0])
        and not _has_multiple_period_tokens(lines[-1])
    ):
        has_explicit_delimiter = any(
            line.count("|") >= 2 or "\t" in line or bool(re.search(r"\S {2,}\S", line))
            for line in lines
        )
        if has_explicit_delimiter:
            return True
        if not stripped.endswith((".", "!", "?")):
            first_row_idx = next(
                i for i, line in enumerate(lines) if _is_single_line_table_row(line)
            )
            if all(
                _is_wrapped_prefix_for_next_row(lines[k], lines[k + 1])
                for k in range(first_row_idx)
            ):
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


def _is_single_line_table_segment(segment: str) -> bool:
    """Return True if a table segment represents a single-line (or wrapped) table row."""
    return any(_is_single_line_table_row(line) for line in segment.splitlines() if line.strip())


_ROW_VALUE_CELL_RE = re.compile(
    r"(?<!\w)(?:\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|\$?\d+(?:\.\d+)?)[%+]?(?!\w)"
)
_STANDALONE_CURRENCY_RE = re.compile(r"^(?:[$€£¥]|US\$|USD|EUR|GBP)$")
_CURRENCY_FAMILY_MAP: dict[str, str] = {
    "$": "USD",
    "US$": "USD",
    "USD": "USD",
    "€": "EUR",
    "EUR": "EUR",
    "£": "GBP",
    "GBP": "GBP",
    "¥": "¥",
}
_GENERIC_COL_KEY_RE = re.compile(r"^col\d+$", re.IGNORECASE)


def _normalize_column_key(raw_key: str) -> str:
    return " ".join(raw_key.strip().lower().split())


def _is_specific_column_key(key: str | None) -> bool:
    return bool(key) and not _GENERIC_COL_KEY_RE.fullmatch(key)


@dataclass(frozen=True)
class _PipeRowStructure:
    caption: str | None
    keys: tuple[str | None, ...]
    raw_pipe_count: int
    currencies: frozenset[str] = frozenset()


def _parse_pipe_row_structure(segment: str) -> _PipeRowStructure | None:
    """Parse caption and normalized non-currency column keys from a pipe row.

    Used strictly for structural comparison; original evidence text is never
    modified.
    """
    for line in segment.splitlines():
        stripped = line.strip()
        if not stripped or not _is_single_line_table_row(stripped):
            continue
        if stripped.count("|") < 2 and "|" not in stripped:
            continue
        raw_pipe_count = stripped.count("|")
        caption: str | None = None
        body = stripped
        cap_match = _TABLE_CAPTION_PREFIX_RE.match(body)
        if cap_match:
            caption = " ".join(cap_match.group(1).strip().lower().split())
            body = body[cap_match.end():]
        cells = body.split("|")
        keys: list[str | None] = []
        currencies: set[str] = set()
        for cell in cells:
            cell_s = cell.strip()
            if not cell_s:
                continue
            if ":" in cell_s:
                raw_key, raw_val = cell_s.split(":", 1)
                val_s = raw_val.strip()
                # Ignore standalone currency-symbol cells (e.g. "Col2: $", "31,: $")
                # for structural schema comparison only, while retaining currency
                # family identity to prevent merging conflicting currency units.
                if _STANDALONE_CURRENCY_RE.fullmatch(val_s):
                    currencies.add(_CURRENCY_FAMILY_MAP[val_s])
                    continue
                key_norm = _normalize_column_key(raw_key)
                if key_norm and len(key_norm) <= 80:
                    keys.append(key_norm)
                else:
                    keys.append(None)
            else:
                if _STANDALONE_CURRENCY_RE.fullmatch(cell_s):
                    currencies.add(_CURRENCY_FAMILY_MAP[cell_s])
                    continue
                keys.append(None)
        return _PipeRowStructure(
            caption=caption,
            keys=tuple(keys),
            raw_pipe_count=raw_pipe_count,
            currencies=frozenset(currencies),
        )
    return None


def _are_pipe_rows_compatible(
    prev_seg: str,
    curr_seg: str,
    *,
    prev_is_chunk_start: bool = False,
) -> bool:
    """Determine whether two consecutive pipe-delimited rows belong to one table.

    Fails closed when table identity is ambiguous: distinct captions never merge,
    conflicting standalone currency families never merge, uncaptioned rows never
    merge into captioned rows (even at chunk index 0, where a truncated prefix
    cannot be distinguished from the end of an unrelated table with matching
    headers), chunk-start suffix rules apply only when ``prev_seg`` is the first
    segment in the chunk, and structured rows never merge solely because pipe or
    column counts match.

    Limitation: when two adjacent tables share identical normalized headers and
    identical/repeated (or missing) captions with no blank line or intervening
    boundary line between them, the extracted text contains no signal that
    distinguishes a table boundary from a continuation of a single table.
    """
    prev = _parse_pipe_row_structure(prev_seg)
    curr = _parse_pipe_row_structure(curr_seg)
    if prev is None or curr is None:
        return False

    if prev.caption is not None and curr.caption is not None and prev.caption != curr.caption:
        return False

    if prev.currencies and curr.currencies and prev.currencies.isdisjoint(curr.currencies):
        return False

    prev_has_schema = prev.caption is not None or any(k is not None for k in prev.keys)
    curr_has_schema = curr.caption is not None or any(k is not None for k in curr.keys)

    if not prev_has_schema and not curr_has_schema:
        # Preserve legacy behavior for plain unkeyed, uncaptioned pipe rows.
        return prev.raw_pipe_count == curr.raw_pipe_count

    # Require positive schema compatibility for structured/captioned rows.
    if prev.caption is not None and curr.caption is None:
        return False

    # Case 1: Both rows carry the exact same explicit [Table: ...] caption and
    # matching normalized non-currency column keys.
    if prev.caption is not None and prev.caption == curr.caption:
        return bool(prev.keys) and prev.keys == curr.keys

    # Case 2: Both uncaptioned with identical normalized column keys (>= 2 keyed
    # columns and at least 1 non-generic header key).
    if prev.caption is None and curr.caption is None and prev.keys == curr.keys:
        keyed = [k for k in prev.keys if k is not None]
        specific = [k for k in prev.keys if _is_specific_column_key(k)]
        return len(keyed) >= 2 and len(specific) >= 1

    # Case 3 (chunk-start uncaptioned -> captioned) intentionally fails closed:
    # without the truncated caption prefix or an external table ID, an
    # uncaptioned row lacking a leading key at chunk index 0 cannot be reliably
    # distinguished from the final row of an unrelated table sharing the same
    # period column headers.

    # Case 4: Chunk-start-truncated first row whose leading header key is a
    # word-boundary suffix of the following row's corresponding header key
    # (e.g. "31," of "for years ended december 31,"), with all trailing keys identical.
    if (
        prev_is_chunk_start
        and prev.caption is None
        and curr.caption is None
        and len(prev.keys) >= 2
        and len(curr.keys) == len(prev.keys) + 1
        and prev.keys[1:] == curr.keys[2:]
        and _is_specific_column_key(prev.keys[0])
        and len(prev.keys[0]) >= 2
        and curr.keys[1] is not None
        and curr.keys[1] != prev.keys[0]
        and curr.keys[1].endswith(f" {prev.keys[0]}")
    ):
        return True

    return False


def _row_structure_signature(segment: str) -> tuple[str, int]:
    """Return a coarse (delimiter_family, column_or_numeric_count) signature for a row."""
    for line in segment.splitlines():
        stripped = line.strip()
        if not stripped or not _is_single_line_table_row(stripped):
            continue
        pipe_count = stripped.count("|")
        if pipe_count >= 2 or (
            pipe_count == 1 and _TABLE_CAPTION_PREFIX_RE.match(stripped)
        ):
            return ("pipe", pipe_count)
        if "\t" in stripped:
            return ("tab", len(stripped.split("\t")))
        return ("space", len(_ROW_VALUE_CELL_RE.findall(stripped)))
    return ("block", 0)


def _are_adjacent_rows_compatible(
    prev_seg: str,
    curr_seg: str,
    *,
    separated_by_blank: bool,
    prev_is_chunk_start: bool = False,
) -> bool:
    """Return True if two consecutive table-row segments belong to the same table."""
    if separated_by_blank:
        return False
    prev_kind, prev_count = _row_structure_signature(prev_seg)
    curr_kind, curr_count = _row_structure_signature(curr_seg)
    if prev_kind != curr_kind:
        return False
    if prev_kind == "pipe":
        return _are_pipe_rows_compatible(
            prev_seg,
            curr_seg,
            prev_is_chunk_start=prev_is_chunk_start,
        )
    if prev_kind == "tab":
        return prev_count == curr_count
    if prev_kind == "space" and prev_count >= 2 and curr_count >= 2:
        return abs(prev_count - curr_count) <= 1 or min(prev_count, curr_count) >= 3
    return True


def _compute_blank_gaps(raw_text: str, segments: tuple[str, ...]) -> tuple[bool, ...]:
    """Return whether each segment was preceded by a blank line in ``raw_text``."""
    gaps: list[bool] = [False] * len(segments)
    cursor = 0
    for idx, seg in enumerate(segments):
        first_line = next((line.strip() for line in seg.splitlines() if line.strip()), "")
        if not first_line:
            continue
        pos = raw_text.find(first_line, cursor)
        if pos == -1:
            continue
        if idx > 0:
            between = raw_text[cursor:pos]
            if re.search(r"\n\s*\n", between):
                gaps[idx] = True
        last_line = next(
            (line.strip() for line in reversed(seg.splitlines()) if line.strip()),
            first_line,
        )
        end_pos = raw_text.find(last_line, pos)
        if end_pos != -1:
            cursor = end_pos + len(last_line)
        else:
            cursor = pos + len(first_line)
    return tuple(gaps)


def _make_window(
    *,
    evidence: EvidenceItem,
    sentence_indices: tuple[int, ...],
    text: str,
    is_overlapping: bool,
    strategy: str = WINDOW_2_STRATEGY,
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=_compute_window_id(
            parent_evidence_id=evidence.evidence_id,
            strategy=strategy,
            sentence_indices=sentence_indices,
            text=text,
        ),
        parent_evidence_id=evidence.evidence_id,
        source_type=evidence.source_type,
        source_id=evidence.source_id,
        chunk_index=evidence.chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        strategy=strategy,
        is_overlapping=is_overlapping,
        retrieval_score=evidence.retrieval_score,
        locator_type=evidence.locator_type,
        locator=dict(evidence.locator) if evidence.locator is not None else None,
    )


def _is_contiguous_indices(indices: tuple[int, ...]) -> bool:
    """Return True if indices is a non-empty, strictly contiguous tuple of ints >= 0."""
    return (
        isinstance(indices, tuple)
        and bool(indices)
        and all(
            not isinstance(i, bool) and isinstance(i, int) and i >= 0
            for i in indices
        )
        and all(b == a + 1 for a, b in zip(indices, indices[1:]))
    )


def build_merged_overlap_window(
    *,
    parent_evidence: EvidenceItem,
    group_windows: Sequence[EvidenceWindow],
    sentence_indices: tuple[int, ...],
) -> EvidenceWindow:
    """Merge an overlapping same-chunk window group into one exact contiguous span.

    Reconstructs the deduplicated sentence span from ``parent_evidence.text``
    using ``sentence_indices`` only when full provenance consistency and exact
    per-window source-text alignment can be proven. Raises ``ValueError`` if
    indices are non-contiguous, focused/modified text cannot be matched to the
    exact source span, or provenance is missing/inconsistent.
    """
    if not isinstance(parent_evidence, EvidenceItem):
        raise ValueError("parent_evidence must be an EvidenceItem.")
    if not group_windows or len(group_windows) < 2:
        raise ValueError("group_windows must contain at least 2 windows.")
    if not _is_contiguous_indices(sentence_indices):
        raise ValueError(
            "sentence_indices must be a non-empty, contiguous, strictly increasing tuple of ints >= 0."
        )

    expected_identity = (
        parent_evidence.evidence_id,
        parent_evidence.source_type,
        parent_evidence.source_id,
        parent_evidence.chunk_index,
    )
    parent_locator = parent_evidence.locator
    has_parent_page = parent_locator is not None and "page_number" in parent_locator
    parent_page = parent_locator.get("page_number") if has_parent_page else None

    sentences = segment_sentences(parent_evidence.text)
    if any(idx >= len(sentences) for idx in sentence_indices):
        raise ValueError(
            f"sentence_indices {sentence_indices!r} out of bounds for parent passage "
            f"with {len(sentences)} sentence(s)."
        )

    seen_window_ids: set[str] = set()
    covered_indices: set[int] = set()
    table_header_flags: list[bool] = []
    merged_is_table_span = all(
        _is_table_row_segment(sentences[idx]) for idx in sentence_indices
    )
    first_merged_idx = sentence_indices[0]
    merged_header = (
        sentences[first_merged_idx - 1].strip()
        if merged_is_table_span
        and first_merged_idx > 0
        and _is_table_header_segment(sentences[first_merged_idx - 1])
        else None
    )

    for win in group_windows:
        if not isinstance(win, EvidenceWindow):
            raise ValueError("All group_windows must be EvidenceWindow instances.")
        if not isinstance(win.window_id, str) or not win.window_id.strip():
            raise ValueError("Overlap group window has an empty or invalid window_id.")
        if win.window_id in seen_window_ids:
            raise ValueError(
                f"Duplicate window_id {win.window_id!r} in overlap group."
            )
        seen_window_ids.add(win.window_id)

        win_identity = (
            win.parent_evidence_id,
            win.source_type,
            win.source_id,
            win.chunk_index,
        )
        if win_identity != expected_identity:
            raise ValueError(
                "Overlap group windows have inconsistent source/parent/chunk provenance."
            )
        if win.locator_type != parent_evidence.locator_type:
            raise ValueError(
                "Overlap group window locator_type does not match parent evidence."
            )
        win_locator = win.locator
        has_win_page = win_locator is not None and "page_number" in win_locator
        win_page = win_locator.get("page_number") if has_win_page else None
        if win_page != parent_page or has_win_page != has_parent_page:
            raise ValueError(
                "Overlap group window page_number does not match parent evidence."
            )

        if not _is_contiguous_indices(win.sentence_indices):
            raise ValueError(
                f"Window {win.window_id!r} has non-contiguous or invalid sentence_indices "
                f"{win.sentence_indices!r}."
            )
        if any(idx >= len(sentences) for idx in win.sentence_indices):
            raise ValueError(
                f"Window {win.window_id!r} sentence_indices {win.sentence_indices!r} "
                f"out of bounds for parent passage with {len(sentences)} sentence(s)."
            )
        if not set(win.sentence_indices).issubset(sentence_indices):
            raise ValueError(
                f"Window {win.window_id!r} sentence_indices {win.sentence_indices!r} "
                f"do not match requested merged span {sentence_indices!r}."
            )
        covered_indices.update(win.sentence_indices)

        # Verify that each input window's text matches the exact parent span for
        # its sentence_indices. Never restore removed/focused text or approximate.
        win_segments = [sentences[idx].strip() for idx in win.sentence_indices]
        if any(not s for s in win_segments):
            raise ValueError(
                f"Window {win.window_id!r} maps to an empty sentence segment."
            )
        win_is_table = all(
            _is_table_row_segment(sentences[idx]) for idx in win.sentence_indices
        )
        if win_is_table:
            expected_plain = "\n".join(win_segments)
            if win.text == expected_plain:
                table_header_flags.append(False)
            elif (
                merged_header
                and win.text == f"{merged_header}\n{expected_plain}"
            ):
                table_header_flags.append(True)
            else:
                raise ValueError(
                    f"Window {win.window_id!r} text does not exactly match parent "
                    "table source span; refusing approximate reconstruction."
                )
        else:
            expected_prose = " ".join(win_segments)
            if win.text != expected_prose:
                raise ValueError(
                    f"Window {win.window_id!r} text does not exactly match parent "
                    "source span; refusing approximate reconstruction."
                )

    if covered_indices != set(sentence_indices):
        raise ValueError(
            "Overlap group windows do not exactly cover the requested contiguous "
            f"sentence_indices {sentence_indices!r}."
        )

    selected = [sentences[idx].strip() for idx in sentence_indices]
    if any(not s for s in selected):
        raise ValueError("Merged span contains an empty sentence segment.")

    if merged_is_table_span:
        if table_header_flags and len(set(table_header_flags)) > 1:
            raise ValueError(
                "Overlap group table windows have inconsistent header provenance."
            )
        joined = "\n".join(selected)
        if merged_header and table_header_flags and all(table_header_flags):
            joined = f"{merged_header}\n{joined}"
    else:
        joined = " ".join(selected)

    return _make_window(
        evidence=parent_evidence,
        sentence_indices=sentence_indices,
        text=joined,
        is_overlapping=True,
        strategy=WINDOW_2_MERGED_OVERLAP_STRATEGY,
    )


def _select_bounded_table_windows(
    deduped_planned: list[tuple[tuple[int, ...], str, bool, int | None]],
    *,
    max_windows: int,
    evidence_id: str,
) -> list[tuple[tuple[int, ...], str, bool, int | None]]:
    """Bound multi-row (2-4) table windows to ``max_windows`` deterministically.

    Preserves all base windows (single-row table windows, block rows, and prose
    windows) and evenly samples 2-, 3-, and 4-row windows across the table when
    the full sliding set exceeds ``max_windows``.
    """
    if len(deduped_planned) <= max_windows:
        return deduped_planned

    base_count = sum(1 for item in deduped_planned if item[3] is None)
    if base_count > max_windows:
        raise ValueError(
            f"Passage {evidence_id!r} produced {base_count} window_2 windows, "
            f"exceeding max_windows={max_windows}."
        )

    budget = max_windows - base_count
    tiers = (2, 3, 4)
    tier_positions: dict[int, list[int]] = {
        size: [
            pos for pos, item in enumerate(deduped_planned) if item[3] == size
        ]
        for size in tiers
    }

    quotas: dict[int, int] = {size: 0 for size in tiers}
    remaining = budget
    active_tiers = [size for size in tiers if tier_positions[size]]
    while remaining > 0 and active_tiers:
        next_active: list[int] = []
        share = max(1, remaining // len(active_tiers))
        for size in active_tiers:
            if remaining == 0:
                break
            cap = len(tier_positions[size]) - quotas[size]
            take = min(share, cap, remaining)
            quotas[size] += take
            remaining -= take
            if quotas[size] < len(tier_positions[size]):
                next_active.append(size)
        active_tiers = next_active

    keep_positions: set[int] = {
        pos for pos, item in enumerate(deduped_planned) if item[3] is None
    }
    for size in tiers:
        positions = tier_positions[size]
        quota = quotas[size]
        if quota <= 0:
            continue
        if quota >= len(positions):
            keep_positions.update(positions)
        elif quota == 1:
            keep_positions.add(positions[0])
        else:
            n = len(positions)
            for i in range(quota):
                sample_idx = i * (n - 1) // (quota - 1)
                keep_positions.add(positions[sample_idx])

    return [
        item for pos, item in enumerate(deduped_planned) if pos in keep_positions
    ]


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
    # (carrying its column header when a header immediately precedes a table)
    # and generate 2-4 consecutive-row windows within each contiguous table run
    # (with or without an active header), while applying standard window_2
    # sliding only within contiguous prose runs.
    blank_gaps = _compute_blank_gaps(evidence.text, sentences)
    planned: list[tuple[tuple[int, ...], str, bool, int | None]] = []
    idx = 0
    while idx < count:
        if table_flags[idx]:
            row_text = sentences[idx].strip()
            if _is_single_line_table_segment(sentences[idx]):
                if (
                    idx > 0
                    and not table_flags[idx - 1]
                    and _is_table_header_segment(sentences[idx - 1])
                ):
                    header_text = sentences[idx - 1].strip()
                    # Remove the standalone header-only window if it was just emitted
                    # as a single non-overlapping prose segment.
                    if planned and planned[-1] == ((idx - 1,), header_text, False, None):
                        planned.pop()
                    active_header: str | None = header_text
                else:
                    active_header = None

                run_start = idx
                idx += 1
                while (
                    idx < count
                    and table_flags[idx]
                    and _is_single_line_table_segment(sentences[idx])
                    and _are_adjacent_rows_compatible(
                        sentences[idx - 1],
                        sentences[idx],
                        separated_by_blank=blank_gaps[idx],
                        prev_is_chunk_start=(idx - 1 == 0),
                    )
                ):
                    idx += 1
                run_end = idx

                # Preserve existing single-row windows (with active header if present).
                for row_idx in range(run_start, run_end):
                    single_text = (
                        f"{active_header}\n{sentences[row_idx].strip()}"
                        if active_header is not None
                        else sentences[row_idx].strip()
                    )
                    planned.append(((row_idx,), single_text, False, None))

                # Generate additional sliding windows of 2-4 consecutive rows
                # (with or without an active header) without crossing table boundaries.
                for multi_size in (2, 3, 4):
                    if run_end - run_start >= multi_size:
                        for start in range(run_start, run_end - multi_size + 1):
                            end = start + multi_size
                            indices = tuple(range(start, end))
                            joined_rows = "\n".join(
                                sentences[i].strip() for i in indices
                            )
                            multi_text = (
                                f"{active_header}\n{joined_rows}"
                                if active_header is not None
                                else joined_rows
                            )
                            planned.append((indices, multi_text, True, multi_size))
            else:
                planned.append(((idx,), row_text, False, None))
                idx += 1
            continue

        run_start = idx
        while idx < count and not table_flags[idx]:
            idx += 1
        run_len = idx - run_start
        if run_len <= window_size:
            indices = tuple(range(run_start, idx))
            joined = " ".join(s.strip() for s in sentences[run_start:idx])
            planned.append((indices, joined, False, None))
        else:
            for start in range(run_start, idx - window_size + 1):
                end = start + window_size
                indices = tuple(range(start, end))
                joined = " ".join(s.strip() for s in sentences[start:end])
                planned.append((indices, joined, True, None))

    deduped_planned: list[tuple[tuple[int, ...], str, bool, int | None]] = []
    seen_keys: set[tuple[tuple[int, ...], str]] = set()
    for indices, text, is_overlapping, multi_size in planned:
        key = (indices, text)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped_planned.append((indices, text, is_overlapping, multi_size))

    bounded_planned = _select_bounded_table_windows(
        deduped_planned,
        max_windows=max_windows,
        evidence_id=evidence.evidence_id,
    )

    return tuple(
        _make_window(
            evidence=evidence,
            sentence_indices=indices,
            text=text,
            is_overlapping=is_overlapping,
        )
        for indices, text, is_overlapping, _ in bounded_planned
    )
