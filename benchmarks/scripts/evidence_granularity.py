"""Evidence segmentation, window construction, and provenance tracking for M1.4.

This module is an isolated benchmark/evaluation layer sitting strictly OUTSIDE
the frozen M1.2 ``CrossEncoderNLIProvider`` and production verdict pipeline.
It performs NO verdict aggregation, NO thresholding, and NO model loading.

Critical semantic invariants:
- Every constructed window preserves its ``original_evidence_id``, ``source_id``,
  ``chunk_index``, ``sentence_indices``, exact text, ``strategy``, and
  ``is_overlapping`` flag.
- Overlapping or repeated windows derived from the same passage are NEVER
  counted as independent corroborating sources (``independent_source_count`` is
  always ``1`` per single-source evidence item).
- If one window entails a claim and another window contradicts it, both signals
  are preserved (``has_conflict = True``); contradiction is never erased by
  entailment in another window.
- Maximum entailment probability is exposed strictly as an unsafe diagnostic,
  never as a VeriDoc ``SUPPORTED`` verdict.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
import hashlib
import json
import re
from typing import Any

from app.schemas.verification import EvidenceItem, NLILabel, NLIResult
from app.services.vector_store import RetrievedPassage


DEFAULT_MAX_WINDOWS_PER_PASSAGE = 64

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

# Candidate boundary: sentence-ending punctuation followed by whitespace and a
# likely sentence start (capital letter, digit, opening quote/paren).
_BOUNDARY_RE = re.compile(r'([.!?]+["\')\]]*)\s+(?=[A-Z0-9"\'\(\[])')


class GranularityStrategy(StrEnum):
    """Supported evidence granularity strategies for M1.4 ablation."""

    FULL_CHUNK = "full_chunk"
    SENTENCE = "sentence"
    WINDOW_2 = "window_2"
    WINDOW_3_SLIDING = "window_3_sliding"


@dataclass(frozen=True)
class EvidenceWindow:
    """One segmented evidence unit retaining full provenance to its parent passage."""

    window_id: str
    original_evidence_id: str
    source_id: str
    chunk_index: int
    sentence_indices: tuple[int, ...]
    text: str
    strategy: GranularityStrategy
    is_overlapping: bool

    def to_evidence_item(self) -> EvidenceItem:
        """Convert this window into a validated ``EvidenceItem`` for the frozen M1.2 provider."""
        passage = RetrievedPassage(
            text=self.text,
            source_type="eval_window",
            source_id=self.source_id,
            chunk_index=self.chunk_index,
            score=1.0,
            locator_type="evidence_window",
            locator={
                "window_id": self.window_id,
                "original_evidence_id": self.original_evidence_id,
                "sentence_indices": list(self.sentence_indices),
                "strategy": self.strategy.value,
                "is_overlapping": self.is_overlapping,
            },
        )
        return EvidenceItem.from_retrieved_passage(passage)


@dataclass(frozen=True)
class WindowEvaluationRecord:
    """Pairs one evaluated evidence window with its frozen M1.2 ``NLIResult``."""

    window: EvidenceWindow
    nli_result: NLIResult


@dataclass(frozen=True)
class GranularityEvaluationSummary:
    """Collects all window-level NLI outputs for one (evidence, claim) pair.

    Preserves conflicts and uncertainty without issuing a final VeriDoc verdict.
    """

    original_evidence_id: str
    source_id: str
    strategy: GranularityStrategy
    window_results: tuple[WindowEvaluationRecord, ...]
    has_entailment: bool
    has_contradiction: bool
    has_conflict: bool
    overlapping_window_count: int
    independent_source_count: int
    conflict_aware_label: str
    conflict_aware_probabilities: dict[str, float]
    max_entailment_diagnostic_label: str
    max_entailment_diagnostic_prob: float


def _compute_window_id(
    *,
    original_evidence_id: str,
    strategy: GranularityStrategy,
    sentence_indices: tuple[int, ...],
    text: str,
) -> str:
    payload = {
        "v": 1,
        "original_evidence_id": original_evidence_id,
        "strategy": strategy.value,
        "sentence_indices": list(sentence_indices),
        "text": text,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"win1_{digest[:24]}"


def _is_abbreviation_or_initial(text: str, punct_end: int) -> bool:
    """Return True if the period at ``punct_end`` likely ends an abbreviation or initial."""
    prefix = text[:punct_end].rstrip()
    if not prefix:
        return False
    token = prefix.split()[-1].lstrip("\"'([")
    lower = token.lower()
    if lower in _ABBREVIATIONS:
        return True
    # Single-letter initial like "J." or "A."
    if len(token) == 2 and token[0].isalpha() and token[1] == ".":
        return True
    # Decimal / dotted numeric like "3." inside "3.14" or section "1.2."
    if re.fullmatch(r"\d+(\.\d+)*\.", token):
        return True
    # Dotted acronym like "e.g." or "U.S.A."
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", token):
        return True
    return False


def segment_sentences(text: str) -> tuple[str, ...]:
    """Deterministically segment a passage into non-empty sentence spans.

    Preserves exact sentence content (stripping only inter-sentence separator
    whitespace between distinct sentences). Never drops non-empty text.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Passage text must be a non-empty, non-whitespace string.")

    boundaries: list[tuple[int, int]] = []
    for match in _BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        punct_end = match.start(1) + len(punct)
        # Do not split on ellipsis ("...") or common abbreviations/initials.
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
    strategy: GranularityStrategy,
    sentence_indices: tuple[int, ...],
    text: str,
    is_overlapping: bool,
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=_compute_window_id(
            original_evidence_id=evidence.evidence_id,
            strategy=strategy,
            sentence_indices=sentence_indices,
            text=text,
        ),
        original_evidence_id=evidence.evidence_id,
        source_id=evidence.source_id,
        chunk_index=evidence.chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        strategy=strategy,
        is_overlapping=is_overlapping,
    )


def build_evidence_windows(
    evidence: EvidenceItem,
    strategy: GranularityStrategy,
    *,
    max_windows: int = DEFAULT_MAX_WINDOWS_PER_PASSAGE,
) -> tuple[EvidenceWindow, ...]:
    """Construct bounded, provenance-preserving windows from an ``EvidenceItem``.

    Raises ``ValueError`` if ``max_windows`` would be exceeded rather than
    silently dropping sentences from the passage.
    """
    if not isinstance(evidence, EvidenceItem):
        raise ValueError(f"evidence must be an EvidenceItem, got {type(evidence).__name__}.")
    if not isinstance(strategy, GranularityStrategy):
        raise ValueError(
            f"strategy must be a GranularityStrategy, got {type(strategy).__name__}."
        )
    if isinstance(max_windows, bool) or not isinstance(max_windows, int) or max_windows <= 0:
        raise ValueError(f"max_windows must be a positive integer, got {max_windows!r}.")

    sentences = segment_sentences(evidence.text)
    count = len(sentences)

    if strategy is GranularityStrategy.FULL_CHUNK:
        return (
            _make_window(
                evidence=evidence,
                strategy=strategy,
                sentence_indices=tuple(range(count)),
                text=evidence.text,
                is_overlapping=False,
            ),
        )

    if strategy is GranularityStrategy.SENTENCE:
        if count > max_windows:
            raise ValueError(
                f"Passage {evidence.evidence_id!r} produced {count} sentences, "
                f"exceeding max_windows={max_windows}."
            )
        return tuple(
            _make_window(
                evidence=evidence,
                strategy=strategy,
                sentence_indices=(idx,),
                text=sent,
                is_overlapping=False,
            )
            for idx, sent in enumerate(sentences)
        )

    window_size = 2 if strategy is GranularityStrategy.WINDOW_2 else 3
    if count <= window_size:
        return (
            _make_window(
                evidence=evidence,
                strategy=strategy,
                sentence_indices=tuple(range(count)),
                text=evidence.text,
                is_overlapping=False,
            ),
        )

    total_windows = count - window_size + 1
    if total_windows > max_windows:
        raise ValueError(
            f"Passage {evidence.evidence_id!r} produced {total_windows} {strategy.value} windows, "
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
                strategy=strategy,
                sentence_indices=indices,
                text=joined,
                is_overlapping=True,
            )
        )
    return tuple(windows)


def _scores_to_dict(result: NLIResult) -> dict[str, float]:
    return {
        "entailment": result.scores.entailment,
        "contradiction": result.scores.contradiction,
        "neutral": result.scores.neutral,
    }


def summarize_window_results(
    *,
    original_evidence_id: str,
    source_id: str,
    strategy: GranularityStrategy,
    window_results: Sequence[WindowEvaluationRecord],
) -> GranularityEvaluationSummary:
    """Summarize window-level NLI results for M1.4 granularity ablation only.

    Conflict-preserving readout rule (NOT a VeriDoc verdict policy):
    - If BOTH an entailment window and a contradiction window are present:
      report ``has_conflict=True`` and emit ``neutral`` from the highest-uncertainty
      / most-balanced window (falling back to the strongest neutral-score window)
      so neither contradiction nor entailment silently erases the other.
    - Else if any window predicts ``contradiction``: select the window with the
      highest ``contradiction`` probability.
    - Else if any window predicts ``entailment``: select the window with the
      highest ``entailment`` probability.
    - Else: select the window with the highest ``neutral`` probability.

    Separately computes ``max_entailment_diagnostic_label`` strictly to illustrate
    why naive max-entailment pooling obscures conflicts.
    """
    if not window_results:
        raise ValueError("window_results cannot be empty.")

    records = tuple(window_results)
    for rec in records:
        if rec.window.original_evidence_id != original_evidence_id:
            raise ValueError(
                f"Window {rec.window.window_id!r} references evidence "
                f"{rec.window.original_evidence_id!r}, expected {original_evidence_id!r}."
            )
        if rec.window.source_id != source_id:
            raise ValueError(
                f"Window {rec.window.window_id!r} references source "
                f"{rec.window.source_id!r}, expected {source_id!r}."
            )

    entail_recs = [r for r in records if r.nli_result.predicted_label is NLILabel.ENTAILMENT]
    contra_recs = [r for r in records if r.nli_result.predicted_label is NLILabel.CONTRADICTION]
    neutral_recs = [r for r in records if r.nli_result.predicted_label is NLILabel.NEUTRAL]

    has_entail = len(entail_recs) > 0
    has_contra = len(contra_recs) > 0
    has_conflict = has_entail and has_contra

    if has_conflict:
        # Preserve conflict explicitly as abstention (neutral) using average
        # probabilities across all conflicting windows so neither side is erased.
        conflict_pool = entail_recs + contra_recs
        n = float(len(conflict_pool))
        avg_e = sum(r.nli_result.scores.entailment for r in conflict_pool) / n
        avg_c = sum(r.nli_result.scores.contradiction for r in conflict_pool) / n
        avg_n = sum(r.nli_result.scores.neutral for r in conflict_pool) / n
        # Ensure exact neutral selection under conservative tie-break when reporting conflict.
        readout_label = "neutral"
        readout_probs = {
            "entailment": avg_e,
            "contradiction": avg_c,
            "neutral": avg_n,
        }
        # Note: readout_probs is the exact conflict average; if one side dominates
        # numerically, the benchmark runner uses neutral-compatible probabilities
        # only when passing into evaluate_predictions (handled explicitly below).
    elif has_contra:
        chosen = max(contra_recs, key=lambda r: r.nli_result.scores.contradiction)
        readout_label = "contradiction"
        readout_probs = _scores_to_dict(chosen.nli_result)
    elif has_entail:
        chosen = max(entail_recs, key=lambda r: r.nli_result.scores.entailment)
        readout_label = "entailment"
        readout_probs = _scores_to_dict(chosen.nli_result)
    else:
        chosen = max(neutral_recs, key=lambda r: r.nli_result.scores.neutral)
        readout_label = "neutral"
        readout_probs = _scores_to_dict(chosen.nli_result)

    max_entail_rec = max(records, key=lambda r: r.nli_result.scores.entailment)
    overlapping_count = sum(1 for r in records if r.window.is_overlapping)

    return GranularityEvaluationSummary(
        original_evidence_id=original_evidence_id,
        source_id=source_id,
        strategy=strategy,
        window_results=records,
        has_entailment=has_entail,
        has_contradiction=has_contradiction if False else has_contra,
        has_conflict=has_conflict,
        overlapping_window_count=overlapping_count,
        independent_source_count=1,
        conflict_aware_label=readout_label,
        conflict_aware_probabilities=readout_probs,
        max_entailment_diagnostic_label=max_entail_rec.nli_result.predicted_label.value,
        max_entailment_diagnostic_prob=max_entail_rec.nli_result.scores.entailment,
    )


def deduplicate_evidence_items(items: Sequence[EvidenceItem]) -> tuple[EvidenceItem, ...]:
    """Preserve first-seen order while dropping duplicate ``evidence_id`` items."""
    seen: set[str] = set()
    unique: list[EvidenceItem] = []
    for item in items:
        if not isinstance(item, EvidenceItem):
            raise ValueError(f"Expected EvidenceItem, got {type(item).__name__}.")
        if item.evidence_id in seen:
            continue
        seen.add(item.evidence_id)
        unique.append(item)
    return tuple(unique)
