"""Verification contracts linking claims, retrieved evidence, NLI results, and verdicts.

These schemas define data boundaries only. They perform no NLI inference,
conflict detection, threshold calibration, or verdict aggregation. A verdict
represents consistency with the selected evidence, not objective real-world
truth. Execution failures in downstream NLI providers must be raised as
exceptions rather than returned as ``INSUFFICIENT_EVIDENCE``.
"""

from __future__ import annotations

from enum import StrEnum
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.services.vector_store import RetrievedPassage


# Numerical validation tolerance for NLI probability distributions only.
# This is NOT a confidence threshold or verdict threshold.
NLI_SCORE_SUM_TOLERANCE = 1e-6


class Verdict(StrEnum):
    """Supported claim-level verification verdicts."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class NLILabel(StrEnum):
    """Canonical Natural Language Inference class labels."""

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"


# Deterministic tie-break order when two or more NLI scores are equal.
# Conservative order prefers abstention (neutral) over contradiction over entailment.
_NLI_TIE_BREAK_ORDER: tuple[NLILabel, ...] = (
    NLILabel.NEUTRAL,
    NLILabel.CONTRADICTION,
    NLILabel.ENTAILMENT,
)


def _validate_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} cannot be empty.")
    return stripped


def _validate_strict_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number, not {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be a finite number.")
    return result


def derive_evidence_id(passage: RetrievedPassage) -> str:
    """Derive a deterministic metadata-based identifier from a ``RetrievedPassage``.

    Format:
    - PDF with ``page_number``: ``pdf:{source_id}:p{page_number}:c{chunk_index}``
    - Otherwise: ``{source_type}:{source_id}:c{chunk_index}``

    Limitations:
    - This is NOT the original Qdrant point ID (``RetrievedPassage`` does not
      expose it).
    - It identifies a chunk position within a source snapshot only and is NOT
      guaranteed to remain stable if the source is re-chunked or re-indexed.
    """
    source_type = _validate_non_empty_str(passage.source_type, "source_type")
    source_id = _validate_non_empty_str(passage.source_id, "source_id")
    if (
        isinstance(passage.chunk_index, bool)
        or not isinstance(passage.chunk_index, int)
        or passage.chunk_index < 0
    ):
        raise ValueError("chunk_index must be a non-negative integer.")

    if source_type == "pdf" and passage.page_number is not None:
        return f"{source_type}:{source_id}:p{passage.page_number}:c{passage.chunk_index}"
    return f"{source_type}:{source_id}:c{passage.chunk_index}"


class NLIScores(BaseModel):
    """Probability distribution returned by an NLI model for one pair.

    Each score must be a finite number in ``[0.0, 1.0]`` and the three scores
    must sum to ``1.0`` within ``NLI_SCORE_SUM_TOLERANCE`` (``1e-6``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    entailment: float
    contradiction: float
    neutral: float

    @field_validator("entailment", "contradiction", "neutral", mode="before")
    @classmethod
    def _validate_probability(cls, value: Any, info: Any) -> float:
        number = _validate_strict_finite_number(value, info.field_name)
        if number < 0.0 or number > 1.0:
            raise ValueError(f"{info.field_name} must be between 0.0 and 1.0 inclusive.")
        return number

    @model_validator(mode="after")
    def _validate_sum(self) -> NLIScores:
        total = self.entailment + self.contradiction + self.neutral
        if abs(total - 1.0) > NLI_SCORE_SUM_TOLERANCE:
            raise ValueError(
                f"NLI scores must sum to 1.0 within {NLI_SCORE_SUM_TOLERANCE}; got {total}."
            )
        return self

    def predicted_label(self) -> NLILabel:
        """Return the highest-scoring label using deterministic conservative tie-breaking.

        Tie-break precedence: ``neutral`` > ``contradiction`` > ``entailment``.
        """
        values = {
            NLILabel.ENTAILMENT: self.entailment,
            NLILabel.CONTRADICTION: self.contradiction,
            NLILabel.NEUTRAL: self.neutral,
        }
        return max(_NLI_TIE_BREAK_ORDER, key=lambda label: values[label])


class EvidenceItem(BaseModel):
    """Verification-layer representation of one retrieved evidence passage.

    ``retrieval_score`` is strictly separate from NLI scores and reflects
    retrieval similarity only, not entailment or factual support.

    ``evidence_id`` is a metadata-derived identifier, NOT the original Qdrant
    point ID, and is NOT guaranteed to persist across re-indexing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    source_type: str
    source_id: str
    evidence_id: str
    chunk_index: int = Field(ge=0, strict=True)
    locator_type: str | None = None
    locator: dict[str, Any] | None = None
    retrieval_score: float

    @field_validator("text", "source_type", "source_id", "evidence_id", mode="before")
    @classmethod
    def _validate_required_text(cls, value: Any, info: Any) -> str:
        return _validate_non_empty_str(value, info.field_name)

    @field_validator("locator_type", mode="before")
    @classmethod
    def _validate_locator_type(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_non_empty_str(value, "locator_type")

    @field_validator("retrieval_score", mode="before")
    @classmethod
    def _validate_retrieval_score(cls, value: Any) -> float:
        return _validate_strict_finite_number(value, "retrieval_score")

    @classmethod
    def from_retrieved_passage(cls, passage: RetrievedPassage) -> EvidenceItem:
        """Convert a ``RetrievedPassage`` into an ``EvidenceItem`` without modifying retrieval."""
        return cls(
            text=passage.text,
            source_type=passage.source_type,
            source_id=passage.source_id,
            evidence_id=derive_evidence_id(passage),
            chunk_index=passage.chunk_index,
            locator_type=passage.locator_type,
            locator=dict(passage.locator) if passage.locator is not None else None,
            retrieval_score=passage.score,
        )


class NLIResult(BaseModel):
    """Single premise/hypothesis NLI evaluation result with model provenance.

    ``scores`` and ``predicted_label`` describe model output for one pair only
    and do not establish real-world factual truth.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scores: NLIScores
    predicted_label: NLILabel
    model_id: str
    model_revision: str

    @field_validator("model_id", "model_revision", mode="before")
    @classmethod
    def _validate_model_metadata(cls, value: Any, info: Any) -> str:
        return _validate_non_empty_str(value, info.field_name)

    @model_validator(mode="after")
    def _validate_predicted_label_consistency(self) -> NLIResult:
        expected = self.scores.predicted_label()
        if self.predicted_label != expected:
            raise ValueError(
                f"predicted_label '{self.predicted_label}' does not match "
                f"highest-scoring label '{expected}'."
            )
        return self


class ClaimVerificationResult(BaseModel):
    """Structured claim-level verification outcome based on selected evidence.

    A verdict indicates consistency with the supplied evidence only, not
    objective real-world truth. ``has_conflicting_evidence`` is descriptive
    metadata only and does not imply conflict detection logic.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_text: str
    verdict: Verdict
    evidence: list[EvidenceItem] = Field(default_factory=list)
    nli_results: list[NLIResult] = Field(default_factory=list)
    has_conflicting_evidence: bool = False
    reason: str

    @field_validator("claim_text", "reason", mode="before")
    @classmethod
    def _validate_required_strings(cls, value: Any, info: Any) -> str:
        return _validate_non_empty_str(value, info.field_name)
