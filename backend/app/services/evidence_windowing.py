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
from app.services.vector_store import RetrievedPassage


DEFAULT_MAX_WINDOWS_PER_PASSAGE = 64
WINDOW_2_STRATEGY = "window_2"

_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
        "sr.",
        "jr.",
        "st.",
        "vs.",
        "etc.",
        "e.g.",
        "i.e.",
        "u.s.",
        "u.k.",
        "u.n.",
        "no.",
        "fig.",
        "sec.",
        "art.",
        "inc.",
        "ltd.",
        "corp.",
        "co.",
        "jan.",
        "feb.",
        "mar.",
        "apr.",
        "aug.",
        "sept.",
        "oct.",
        "nov.",
        "dec.",
        "p.",
        "pp.",
        "cf.",
        "al.",
        "v.",
    }
)

_BOUNDARY_RE = re.compile(r'([.!?]+["\')\]]*)\s+(?=[A-Z0-9"\'\(\[])')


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


def _is_abbreviation_or_initial(text: str, punct_end: int) -> bool:
    prefix = text[:punct_end].rstrip()
    if not prefix:
        return False
    token = prefix.split()[-1].lstrip("\"'([")
    lower = token.lower()
    if lower in _ABBREVIATIONS:
        return True
    if len(token) == 2 and token[0].isalpha() and token[1] == ".":
        return True
    if re.fullmatch(r"\d+(?:\.\d+)+\.", token):
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", token):
        return True
    return False


def segment_sentences(text: str) -> tuple[str, ...]:
    """Deterministically segment a passage into non-empty sentence spans."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Passage text must be a non-empty, non-whitespace string.")

    boundaries: list[tuple[int, int]] = []
    for match in _BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        punct_end = match.start(1) + len(punct)
        if punct.startswith("...") or (
            punct == "." and _is_abbreviation_or_initial(text, punct_end)
        ):
            continue
        boundaries.append((punct_end, match.end()))

    if not boundaries:
        return (text,)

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

    return tuple(sentences) if sentences else (text,)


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
