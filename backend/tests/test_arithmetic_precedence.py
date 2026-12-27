"""Regression tests for same-window deterministic arithmetic precedence."""

from __future__ import annotations

from app.schemas.verification import (
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
)
from app.services.claim_reasoning import ArithmeticFinding
from app.services.vector_store import RetrievedPassage
from app.services.verdict_aggregation import (
    ClaimAggregationOutcome,
    ReasonCode,
    WindowNLIObservation,
    experimental_m16_aggregation_policy,
)
from app.services.verification_pipeline import _combine_with_arithmetic


def _make_observation(
    *,
    window_id: str,
    text: str,
    label: NLILabel,
    entailment: float,
    contradiction: float,
    neutral: float,
) -> WindowNLIObservation:
    passage = RetrievedPassage(
        text=text,
        source_type="pdf",
        source_id="1ca7628c-09e7-4170-9b90-e4b44928fd66",
        chunk_index=0,
        score=0.9,
        locator_type="page",
        locator={"page_number": 5},
    )
    item = EvidenceItem.from_retrieved_passage(passage)
    nli = NLIResult(
        evidence_id=item.evidence_id,
        predicted_label=label,
        scores=NLIScores(
            contradiction=contradiction,
            entailment=entailment,
            neutral=neutral,
        ),
        model_id="cross-encoder/nli-MiniLM2-L6-H768",
        model_revision="test-rev",
    )
    return WindowNLIObservation(
        window_id=window_id,
        parent_evidence_id=item.evidence_id,
        source_type=item.source_type,
        source_id=item.source_id,
        chunk_index=0,
        sentence_indices=(0,),
        text=text,
        nli_result=nli,
        evidence=item,
    )


def _make_outcome(
    *,
    verdict: Verdict,
    reason_code: ReasonCode,
    has_conflict: bool = False,
) -> ClaimAggregationOutcome:
    return ClaimAggregationOutcome(
        claim_text=(
            "The projected minimum selling price of bio-recycled TPA ($1.18/kg) "
            "is lower than the Q1 2026 price of virgin petroleum-derived TPA ($1.04/kg)."
        ),
        verdict=verdict,
        reason_code=reason_code,
        reason="Test outcome.",
        has_conflict=has_conflict,
        conflicts=(),
        decisive_windows=(),
        stances=(),
        overlap_groups=(),
        sources=(),
        independent_supporting_sources=1 if verdict is Verdict.SUPPORTED else 0,
        duplicates_collapsed=0,
        policy=experimental_m16_aggregation_policy(),
        has_disagreement=has_conflict,
    )


def _contradicting_finding(window_id: str) -> ArithmeticFinding:
    return ArithmeticFinding(
        verdict=Verdict.CONTRADICTED,
        kind="comparison",
        expression="1.18 < 1.04",
        window_id=window_id,
        reason="Computed 1.18 < 1.04: claim is false.",
    )


def test_arithmetic_contradiction_overrides_same_window_nli_entailment() -> None:
    """Reproduces SB-C4: same window where NLI hallucinated E=0.956."""
    policy = experimental_m16_aggregation_policy()
    obs = _make_observation(
        window_id="win_same",
        text=(
            "The projected minimum selling price (MSP) of bio-recycled TPA is "
            "$1.18/kg, compared to $1.04/kg for virgin petroleum-derived TPA in Q1 2026."
        ),
        label=NLILabel.ENTAILMENT,
        entailment=0.956,
        contradiction=0.025,
        neutral=0.019,
    )
    outcome = _make_outcome(
        verdict=Verdict.SUPPORTED,
        reason_code=ReasonCode.SUPPORTED_BY_ENTAILMENT,
    )
    finding = _contradicting_finding("win_same")

    merged, effect = _combine_with_arithmetic(
        outcome, finding, observations=[obs], policy=policy
    )
    assert merged.verdict is Verdict.CONTRADICTED
    assert merged.reason_code is ReasonCode.ARITHMETIC_CONTRADICTION
    assert effect == "applied_over_same_window_nli"


def test_arithmetic_contradiction_with_other_window_entailment_stays_conflict() -> None:
    """Safety guardrail: if another window independently entails, abstain."""
    policy = experimental_m16_aggregation_policy()
    obs_other = _make_observation(
        window_id="win_other",
        text="Separate passage claiming bio-recycled TPA is cheaper.",
        label=NLILabel.ENTAILMENT,
        entailment=0.95,
        contradiction=0.02,
        neutral=0.03,
    )
    obs_same = _make_observation(
        window_id="win_same",
        text="$1.18/kg compared to $1.04/kg.",
        label=NLILabel.ENTAILMENT,
        entailment=0.91,
        contradiction=0.05,
        neutral=0.04,
    )
    outcome = _make_outcome(
        verdict=Verdict.SUPPORTED,
        reason_code=ReasonCode.SUPPORTED_BY_ENTAILMENT,
    )
    finding = _contradicting_finding("win_same")

    merged, effect = _combine_with_arithmetic(
        outcome, finding, observations=[obs_same, obs_other], policy=policy
    )
    assert merged.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert merged.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert merged.has_conflict is True
    assert effect == "conflict_with_nli"


def test_existing_conflict_is_never_overwritten() -> None:
    policy = experimental_m16_aggregation_policy()
    outcome = _make_outcome(
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        reason_code=ReasonCode.CONFLICTING_EVIDENCE,
        has_conflict=True,
    )
    finding = _contradicting_finding("win_same")

    merged, effect = _combine_with_arithmetic(
        outcome, finding, observations=[], policy=policy
    )
    assert merged.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert merged.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert effect == "ignored_existing_conflict"


def test_arithmetic_support_never_overrides_decisive_nli_contradiction() -> None:
    """Asymmetric safety rule: never turn a contradiction into SUPPORTED."""
    policy = experimental_m16_aggregation_policy()
    obs = _make_observation(
        window_id="win_same",
        text="$1.04/kg compared to $1.18/kg.",
        label=NLILabel.CONTRADICTION,
        entailment=0.02,
        contradiction=0.92,
        neutral=0.06,
    )
    outcome = _make_outcome(
        verdict=Verdict.CONTRADICTED,
        reason_code=ReasonCode.CONTRADICTED_BY_EVIDENCE,
    )
    finding = ArithmeticFinding(
        verdict=Verdict.SUPPORTED,
        kind="comparison",
        expression="1.04 < 1.18",
        window_id="win_same",
        reason="Computed 1.04 < 1.18: claim is true.",
    )

    merged, effect = _combine_with_arithmetic(
        outcome, finding, observations=[obs], policy=policy
    )
    assert merged.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert merged.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert effect == "conflict_with_nli"


def test_combine_with_arithmetic_backward_compatible_defaults() -> None:
    outcome = _make_outcome(
        verdict=Verdict.SUPPORTED,
        reason_code=ReasonCode.SUPPORTED_BY_ENTAILMENT,
    )
    merged, effect = _combine_with_arithmetic(outcome, _contradicting_finding("win_same"))
    assert merged.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert merged.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert effect == "conflict_with_nli"
