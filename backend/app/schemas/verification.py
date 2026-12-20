"""Verification contracts linking claims, retrieved evidence, NLI results, and verdicts.

These schemas define data boundaries only. They perform no NLI inference,
conflict detection, threshold calibration, or verdict aggregation. A verdict
represents consistency with the selected evidence, not objective real-world
truth. Execution failures in downstream NLI providers must be raised as
exceptions rather than returned as ``INSUFFICIENT_EVIDENCE``.

Immutability guarantees:
- All models are ``frozen``: attributes cannot be reassigned.
- Collections on ``ClaimVerificationResult`` are tuples and cannot be
  appended to, removed from, or reordered in place.
- ``EvidenceItem.locator`` is rebuilt during validation, so it never shares
  references with the caller's input (including ``RetrievedPassage.locator``).
  The resulting locator dict is NOT recursively immutable; callers must treat
  it as read-only.
"""

from __future__ import annotations

from enum import StrEnum
import hashlib
import json
import math
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    field_validator,
    model_validator,
)

from app.services.vector_store import RetrievedPassage


# Numerical validation tolerance for NLI probability distributions only.
# This is NOT a confidence threshold or verdict threshold.
NLI_SCORE_SUM_TOLERANCE = 1e-6

# Version tag embedded in evidence identifiers. Changing the identity payload
# requires a new version so identifiers from different schemes never compare equal.
EVIDENCE_ID_VERSION = 1
_EVIDENCE_ID_PREFIX = f"ev{EVIDENCE_ID_VERSION}_"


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


# Deterministic tie-break order when two or more NLI scores are exactly equal.
# Conservative order prefers neutral over contradiction over entailment.
_NLI_TIE_BREAK_ORDER: tuple[NLILabel, ...] = (
    NLILabel.NEUTRAL,
    NLILabel.CONTRADICTION,
    NLILabel.ENTAILMENT,
)


def _validate_identifier(value: Any, field_name: str) -> str:
    """Require a non-empty string without surrounding whitespace; never normalize."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{field_name} cannot be empty.")
    if value != value.strip():
        raise ValueError(f"{field_name} cannot have leading or trailing whitespace.")
    return value


def _validate_content_text(value: Any, field_name: str) -> str:
    """Reject whitespace-only text while preserving the original string exactly."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value.strip():
        raise ValueError(f"{field_name} cannot be empty or whitespace-only.")
    return value


def _validate_strict_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} must be a finite number, not {type(value).__name__}."
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} must be a finite number.")
    return result


def _validate_page_number(locator: dict[str, Any] | None) -> None:
    """Require ``locator`` to be a dict or ``None`` and ``page_number`` >= 1 (not a bool)."""
    if locator is None:
        return
    if not isinstance(locator, dict):
        raise ValueError(
            f"Locator must be a dict or None, not {type(locator).__name__}."
        )
    if "page_number" not in locator:
        return
    page = locator["page_number"]
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("Locator 'page_number' must be an integer >= 1.")


def _reject_non_finite_floats(value: Any) -> None:
    """Reject NaN/Infinity anywhere in locator metadata; JSON cannot represent them."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Locator values must not contain NaN or Infinity.")
    if isinstance(value, dict):
        for item in value.values():
            _reject_non_finite_floats(item)
    elif isinstance(value, list):
        for item in value:
            _reject_non_finite_floats(item)


def _compute_evidence_id(
    *,
    text: str,
    source_type: str,
    source_id: str,
    chunk_index: int,
    locator_type: str | None,
    locator: dict[str, Any] | None,
) -> str:
    """Hash a canonical JSON encoding of all passage identity fields.

    JSON string escaping makes the encoding unambiguous, so delimiter
    characters inside any field cannot cause collisions. The retrieval score
    is excluded because it describes a query match, not the passage.
    """
    payload = {
        "version": EVIDENCE_ID_VERSION,
        "source_type": source_type,
        "source_id": source_id,
        "chunk_index": chunk_index,
        "locator_type": locator_type,
        "locator": locator,
        "text": text,
    }
    try:
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Evidence identity fields must be JSON-compatible."
        ) from exc
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{_EVIDENCE_ID_PREFIX}{digest}"


def derive_evidence_id(passage: RetrievedPassage) -> str:
    """Derive the deterministic evidence identifier for a ``RetrievedPassage``.

    The identifier is ``ev1_`` followed by the SHA-256 hex digest of a
    canonical JSON object containing the scheme version, ``source_type``,
    ``source_id``, ``chunk_index``, ``locator_type``, ``locator`` and ``text``.

    What it identifies: one passage's exact content at one location within
    one source, independent of the query that retrieved it.

    Limitations:
    - It is NOT the Qdrant point ID; ``RetrievedPassage`` does not expose it.
    - It is NOT a database identity and is NOT guaranteed to persist across
      re-chunking or re-indexing. Identical content and metadata reproduce the
      same identifier; any change to text, chunking or locator changes it.
    """
    return EvidenceItem.from_retrieved_passage(passage).evidence_id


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
            raise ValueError(
                f"{info.field_name} must be between 0.0 and 1.0 inclusive."
            )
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
        """Return the highest-scoring label using deterministic tie-breaking.

        Tie-break precedence on exact equality: ``neutral`` > ``contradiction``
        > ``entailment``. This is not a confidence threshold or verdict rule.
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

    ``evidence_id`` must equal the identifier derived from this item's
    identity fields (see ``derive_evidence_id``). ``text`` is preserved exactly
    as supplied. ``locator`` must be JSON-compatible.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    source_type: str
    source_id: str
    evidence_id: str
    chunk_index: int = Field(ge=0, strict=True)
    locator_type: str | None = None
    locator: dict[str, JsonValue] | None = None
    retrieval_score: float

    @field_validator("text", mode="before")
    @classmethod
    def _validate_text(cls, value: Any) -> str:
        return _validate_content_text(value, "text")

    @field_validator("source_type", "source_id", "evidence_id", mode="before")
    @classmethod
    def _validate_identifiers(cls, value: Any, info: Any) -> str:
        return _validate_identifier(value, info.field_name)

    @field_validator("locator_type", mode="before")
    @classmethod
    def _validate_locator_type(cls, value: Any) -> str | None:
        if value is None:
            return None
        return _validate_identifier(value, "locator_type")

    @field_validator("locator", mode="after")
    @classmethod
    def _validate_locator(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        _reject_non_finite_floats(value)
        _validate_page_number(value)
        return value

    @field_validator("retrieval_score", mode="before")
    @classmethod
    def _validate_retrieval_score(cls, value: Any) -> float:
        return _validate_strict_finite_number(value, "retrieval_score")

    @model_validator(mode="after")
    def _validate_evidence_id(self) -> EvidenceItem:
        expected = _compute_evidence_id(
            text=self.text,
            source_type=self.source_type,
            source_id=self.source_id,
            chunk_index=self.chunk_index,
            locator_type=self.locator_type,
            locator=self.locator,
        )
        if self.evidence_id != expected:
            raise ValueError(
                "evidence_id does not match the identifier derived from the "
                "evidence identity fields."
            )
        return self

    @classmethod
    def from_retrieved_passage(cls, passage: RetrievedPassage) -> EvidenceItem:
        """Convert a ``RetrievedPassage`` without modifying or aliasing it.

        Raises ``ValueError`` (including ``pydantic.ValidationError``) when the
        passage metadata violates this contract.
        """
        _validate_page_number(passage.locator)
        evidence_id = _compute_evidence_id(
            text=passage.text,
            source_type=passage.source_type,
            source_id=passage.source_id,
            chunk_index=passage.chunk_index,
            locator_type=passage.locator_type,
            locator=passage.locator,
        )
        return cls(
            text=passage.text,
            source_type=passage.source_type,
            source_id=passage.source_id,
            evidence_id=evidence_id,
            chunk_index=passage.chunk_index,
            locator_type=passage.locator_type,
            locator=passage.locator,
            retrieval_score=passage.score,
        )


class NLIResult(BaseModel):
    """NLI output for one (premise=evidence, hypothesis=claim) pair with provenance.

    ``evidence_id`` identifies the evaluated evidence passage. ``scores`` and
    ``predicted_label`` describe model output for that pair only and do not
    establish real-world factual truth.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str
    scores: NLIScores
    predicted_label: NLILabel
    model_id: str
    model_revision: str

    @field_validator("evidence_id", "model_id", "model_revision", mode="before")
    @classmethod
    def _validate_identifiers(cls, value: Any, info: Any) -> str:
        return _validate_identifier(value, info.field_name)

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

    Association rule: evidence IDs are unique, and there is exactly one NLI
    result per evidence item, linked by ``evidence_id``. A result with no
    evidence and no NLI results is valid.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    claim_text: str
    verdict: Verdict
    evidence: tuple[EvidenceItem, ...] = ()
    nli_results: tuple[NLIResult, ...] = ()
    has_conflicting_evidence: bool = Field(default=False, strict=True)
    reason: str

    @field_validator("claim_text", mode="before")
    @classmethod
    def _validate_claim_text(cls, value: Any) -> str:
        return _validate_content_text(value, "claim_text")

    @field_validator("reason", mode="before")
    @classmethod
    def _validate_reason(cls, value: Any) -> str:
        return _validate_identifier(value, "reason")

    @model_validator(mode="after")
    def _validate_evidence_nli_association(self) -> ClaimVerificationResult:
        evidence_ids = [item.evidence_id for item in self.evidence]
        if len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("evidence contains duplicate evidence_id values.")

        nli_ids = [result.evidence_id for result in self.nli_results]
        if len(set(nli_ids)) != len(nli_ids):
            raise ValueError("nli_results contains multiple results for one evidence_id.")

        dangling = set(nli_ids) - set(evidence_ids)
        if dangling:
            raise ValueError(
                f"nli_results reference unknown evidence_id values: {sorted(dangling)}."
            )

        missing = set(evidence_ids) - set(nli_ids)
        if missing:
            raise ValueError(
                f"evidence items lack an NLI result: {sorted(missing)}."
            )
        return self
