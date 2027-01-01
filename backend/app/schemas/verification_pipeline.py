"""API and report schemas for the M1.7 end-to-end verification pipeline.

These schemas wrap the frozen M1.1 contracts (``Verdict``, ``NLILabel``,
``NLIScores``) without modifying ``app.schemas.verification``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.verification import NLILabel, NLIScores, Verdict
from app.services.identifiers import canonical_uuid, canonical_uuid_or_none
from app.services.verdict_aggregation import ConflictScope, ReasonCode


PolicyProfileName = Literal["experimental_m1_6", "legacy"]


class VerificationPipelineRequest(BaseModel):
    """Request payload for end-to-end claim verification."""

    model_config = ConfigDict(extra="forbid")

    response_text: str = Field(
        min_length=1,
        max_length=100_000,
        description="Claim or AI-generated response text to verify.",
    )
    top_k: int | None = Field(
        default=None,
        gt=0,
        le=50,
        description="Optional override for retrieved evidence passages per atomic claim.",
    )
    source_type: str | None = Field(default=None, min_length=1)
    source_id: str | None = Field(default=None, min_length=1)
    document_id: str | None = Field(default=None, min_length=1)
    policy_profile: PolicyProfileName = Field(
        default="experimental_m1_6",
        description=(
            "Verdict aggregation policy profile. 'experimental_m1_6' uses "
            "uncalibrated experimental candidate thresholds (0.80/0.75/0.60). "
            "'legacy' uses the M1.6 baseline (0.50)."
        ),
    )


    @field_validator("document_id")
    @classmethod
    def _canonical_document_id(cls, value: str | None) -> str | None:
        """Documents are keyed by canonical UUID; reject anything else (422)."""
        if value is None:
            return None
        return canonical_uuid(value)

    @model_validator(mode="after")
    def _canonical_scope(self) -> "VerificationPipelineRequest":
        if self.source_type == "pdf" and self.source_id is not None:
            canonical = canonical_uuid_or_none(self.source_id)
            if canonical is not None and canonical != self.source_id:
                object.__setattr__(self, "source_id", canonical)
        if self.document_id is not None:
            if self.source_type is not None and self.source_type != "pdf":
                raise ValueError("document_id can only be combined with source_type='pdf'.")
            if self.source_id is not None and self.source_id != self.document_id:
                raise ValueError("document_id and source_id refer to different sources.")
        return self


class PolicyThresholdSummary(BaseModel):
    """Resolved policy thresholds used for a verification run."""

    model_config = ConfigDict(frozen=True)

    policy_name: str
    is_calibrated: bool = False
    is_production_approved: bool = False
    min_decisive_probability: float
    min_entailment_probability: float
    min_contradiction_probability: float
    min_conflict_probability: float | None
    min_supporting_sources: int


class RelevanceRecord(BaseModel):
    """Why a window was judged relevant to the claim (anchor-based, not similarity)."""

    model_config = ConfigDict(frozen=True)

    reason_code: str
    coverage: float
    matched_terms: list[str]
    missing_terms: list[str]
    dropped_sentence_indices: list[int] = Field(default_factory=list)
    page_furniture_removed: bool = False


class RejectedEvidenceRecord(BaseModel):
    """A retrieved window that was rejected before NLI, with the reason."""

    model_config = ConfigDict(frozen=True)

    window_id: str
    parent_evidence_id: str
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: list[int]
    retrieval_score: float
    text: str
    locator_type: str | None = None
    locator: dict[str, Any] | None = None
    reason_code: str
    coverage: float
    matched_terms: list[str]
    missing_terms: list[str]


class DeterministicFindingRecord(BaseModel):
    """Result of deterministic arithmetic evaluated outside NLI."""

    model_config = ConfigDict(frozen=True)

    kind: str
    verdict: Verdict
    expression: str
    window_id: str
    reason: str
    effect: str


class EvidenceProvenanceRecord(BaseModel):
    """Full evidence provenance and NLI result for one evaluated window."""

    model_config = ConfigDict(frozen=True)

    window_id: str
    evidence_id: str
    parent_evidence_id: str
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: list[int]
    retrieval_score: float
    text: str
    is_overlapping: bool
    locator_type: str | None = None
    locator: dict[str, Any] | None = None
    nli_label: NLILabel
    nli_scores: NLIScores
    decisive: bool
    model_id: str
    model_revision: str
    duplicate_window_ids: list[str] = Field(default_factory=list)
    merged_from_window_ids: list[str] = Field(default_factory=list)
    source_window_id: str | None = None
    relevance: RelevanceRecord | None = None
    entailment_withheld_reason: str | None = None
    contradiction_withheld_reason: str | None = None


class OverlapConflictResolutionRecord(BaseModel):
    """Diagnostic record for same-chunk overlap-group conflict resolution."""

    model_config = ConfigDict(frozen=True)

    source_type: str
    source_id: str
    chunk_index: int
    original_window_ids: list[str]
    entailment_window_ids: list[str]
    contradiction_window_ids: list[str]
    merged_window_id: str | None = None
    merged_sentence_indices: list[int] = Field(default_factory=list)
    status: Literal[
        "resolved_entailment",
        "resolved_contradiction",
        "abstained_uncertain",
        "abstained_untrusted_entailment",
        "abstained_untrusted_contradiction",
        "abstained_token_limit",
        "abstained_nli_error",
        "abstained_missing_provenance",
    ]
    merged_nli_label: NLILabel | None = None
    merged_nli_scores: NLIScores | None = None
    reason: str


class ConflictSummary(BaseModel):
    """Structured record of conflicting or disagreeing evidence windows."""

    model_config = ConfigDict(frozen=True)

    scope: ConflictScope
    entailment_windows: list[str]
    contradiction_windows: list[str]
    source_keys: list[list[str]]


class OverlapGroupSummary(BaseModel):
    """Summary of overlapping evidence windows within one source chunk."""

    model_config = ConfigDict(frozen=True)

    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: list[int]
    window_ids: list[str]


class SourceStanceSummary(BaseModel):
    """Per-source stance rollup preserving window IDs."""

    model_config = ConfigDict(frozen=True)

    source_type: str
    source_id: str
    window_count: int
    overlap_group_count: int
    entailment_windows: list[str]
    contradiction_windows: list[str]
    neutral_windows: list[str]


class AtomicClaimVerificationReport(BaseModel):
    """Verification report for a single atomic claim."""

    model_config = ConfigDict(frozen=True)

    claim_index: int
    claim_text: str
    verdict: Verdict
    reason_code: ReasonCode
    reason: str
    has_conflict: bool
    has_disagreement: bool
    independent_supporting_sources: int
    duplicates_collapsed: int
    evidence_items: list[EvidenceProvenanceRecord]
    conflicts: list[ConflictSummary]
    overlap_groups: list[OverlapGroupSummary]
    sources: list[SourceStanceSummary]
    candidate_windows: int = 0
    relevant_windows: int = 0
    rejected_evidence: list[RejectedEvidenceRecord] = Field(default_factory=list)
    overlap_resolutions: list[OverlapConflictResolutionRecord] = Field(default_factory=list)
    deterministic_finding: DeterministicFindingRecord | None = None


class CompoundClaimVerificationReport(BaseModel):
    """Verification report for an original sentence and its atomic claims."""

    model_config = ConfigDict(frozen=True)

    original_claim_text: str
    start_char: int
    end_char: int
    is_decomposed: bool
    decomposition_limitation: str | None = None
    overall_verdict: Verdict
    overall_reason: str
    atomic_claims: list[AtomicClaimVerificationReport]


class StageLatencyMs(BaseModel):
    """Stage-level latency measurements in milliseconds."""

    model_config = ConfigDict(frozen=True)

    extraction_ms: float
    retrieval_ms: float
    windowing_ms: float
    relevance_ms: float = 0.0
    nli_ms: float
    overlap_resolution_nli_ms: float = 0.0
    aggregation_ms: float
    total_ms: float


class VerificationPipelineResponse(BaseModel):
    """Top-level response for the M1.7 integrated verification pipeline."""

    model_config = ConfigDict(frozen=True)

    evaluation_status: str = "experimental_candidate_not_production_approved"
    window_strategy: str = "window_2"
    policy_profile: str
    policy_thresholds: PolicyThresholdSummary
    overall_verdict: Verdict
    verdicts_summary: dict[str, int] = Field(
        description="Atomic claim verdict counts across all extracted atomic claims.",
    )
    compound_verdicts_summary: dict[str, int] = Field(
        description=(
            "Compound/sentence-level verdict counts from claims[*].overall_verdict "
            "after decomposition limitations and compound rollup."
        ),
    )
    claims: list[CompoundClaimVerificationReport]
    stage_latency_ms: StageLatencyMs
