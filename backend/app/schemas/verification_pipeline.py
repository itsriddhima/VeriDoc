"""API and report schemas for the M1.7 end-to-end verification pipeline.

These schemas wrap the frozen M1.1 contracts (``Verdict``, ``NLILabel``,
``NLIScores``) without modifying ``app.schemas.verification``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.verification import NLILabel, NLIScores, Verdict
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
    nli_ms: float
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
