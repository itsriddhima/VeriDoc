"""Focused unit and integration tests for E2-C1 contradiction_guard."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from app.schemas.verification import (
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
)
from app.services.claim_reasoning import contradiction_guard, entailment_guard
from app.services.evidence_windowing import WINDOW_2_MERGED_OVERLAP_STRATEGY
from app.services.vector_store import RetrievedPassage
from app.services.verdict_aggregation import (
    ReasonCode,
    WindowNLIObservation,
    aggregate_claim_verdict,
    experimental_m16_aggregation_policy,
)
from app.services.verification_pipeline import VerificationPipelineService


def _scores(e: float, c: float, n: float) -> NLIScores:
    return NLIScores(entailment=e, contradiction=c, neutral=n)


def _nli_result(evidence_id: str, e: float, c: float, n: float) -> NLIResult:
    scores = _scores(e, c, n)
    return NLIResult(
        evidence_id=evidence_id,
        model_id="cross-encoder/nli-deberta-v3-base",
        model_revision="rev-test",
        predicted_label=scores.predicted_label(),
        scores=scores,
    )


def _obs(
    window_id: str,
    text: str,
    e: float,
    c: float,
    n: float,
    *,
    source_id: str = "doc-1",
    chunk_index: int = 0,
    sentence_indices: tuple[int, ...] = (0, 1),
) -> WindowNLIObservation:
    nli = _nli_result(f"ev-{window_id}", e, c, n)
    return WindowNLIObservation(
        window_id=window_id,
        parent_evidence_id=f"parent-{chunk_index}",
        source_type="pdf",
        source_id=source_id,
        chunk_index=chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        nli_result=nli,
    )


class _FakeRetrievalService:
    def __init__(self, passages: list[RetrievedPassage]) -> None:
        self._passages = passages

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        return list(self._passages)


class _FakeNLIProvider:
    model_id = "cross-encoder/nli-deberta-v3-base"
    model_revision = "rev-test"

    def __init__(self, scorer: Any) -> None:
        self._scorer = scorer

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        results: list[NLIResult] = []
        for item in evidence:
            scores = self._scorer(claim_text, item)
            results.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    predicted_label=scores.predicted_label(),
                    scores=scores,
                )
            )
        return tuple(results)


# ---------------------------------------------------------------------------
# Unit tests: Required scenarios A-H
# ---------------------------------------------------------------------------


def test_scenario_a_missing_aggregate_with_matching_components() -> None:
    claim = "Total = 500, A = 200, B = 300."
    evidence = "A = 200, B = 300, no reported total."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
    assert result.detail is not None and "500" in result.detail


def test_scenario_b_explicit_aggregate_contradiction_preserved() -> None:
    claim = "Total = 500."
    evidence = "Total = 450."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_c_explicit_component_contradiction_preserved() -> None:
    claim = "Total = 500, A = 200, B = 300."
    evidence = "A = 150, B = 300."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_d_partial_evidence_withheld() -> None:
    claim = "Total = 500, A = 200, B = 300."
    evidence = "A = 200 only."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"
    assert result.detail is not None


def test_scenario_e_reporting_period_mismatch_withheld() -> None:
    claim = "Revenue = 500 in FY2025."
    evidence = "Revenue = 450 in FY2024 only."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "REPORTING_PERIOD_MISMATCH"
    assert result.detail is not None and "2025" in result.detail and "2024" in result.detail


def test_scenario_f_period_overlap_preserves_contradiction() -> None:
    claim = "Revenue = 500 in FY2025."
    evidence = (
        "[Table: Revenue] Col1: Revenue | FY2025: 450 | FY2024: 420"
    )
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_g_qualitative_contradiction_preserved() -> None:
    claim = "The facility was fully operational throughout the quarter."
    evidence = "The facility remained completely shut down throughout the quarter."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_h_rw_ftnt_05_preserved() -> None:
    claim = (
        "As of December 31, 2025, Fortinet operated research and development teams "
        "in China in addition to its engineering teams in North America, India, "
        "Israel, Japan, and Taiwan."
    )
    evidence = (
        "As of December 31, 2025, approximately 78%, 7%, 5%, 3% and 3% of our "
        "research and development teams were located in North America, India, "
        "Israel, Japan and Taiwan, respectively. We do not have research and "
        "development teams located in China."
    )
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_h_rw_txn_05_preserved() -> None:
    claim = (
        "As of December 31, 2025, Texas Instruments had borrowings drawn on its "
        "revolving credit facility and commercial paper outstanding."
    )
    evidence = (
        "The interest rate on borrowings under this credit facility, if drawn, "
        "is indexed to the applicable Term Secured Overnight Financing Rate "
        "(Term SOFR). As of December 31, 2025, our credit facility was undrawn, "
        "and we had no commercial paper outstanding."
    )
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_scenario_h_rw_csco_05_preserved() -> None:
    claim = (
        "Cisco's net cash provided by operating activities increased in fiscal "
        "year 2026 compared to fiscal year 2025."
    )
    evidence_1 = (
        "The following table reconciles our net cash provided by operating "
        "activities to free cash flow (in millions):\n\n"
        "Years Ended: Net cash provided by operating activities | "
        "July 25, 2026 July 26, 2025 July 27, 2024: $ 14,177 $ 14,193 $ 10,880\n\n"
        "Our net cash provided by operating activities in fiscal 2026 was flat "
        "compared to fiscal 2025, primarily driven by"
    )
    evidence_2 = (
        "10,210\n\nOur net cash provided by operating activities in fiscal 2026 "
        "was flat compared to fiscal 2025, primarily driven by higher cash "
        "collections offset by higher payments."
    )
    assert contradiction_guard(claim, evidence_1).trusted is True
    assert contradiction_guard(claim, evidence_2).trusted is True


def test_rw_csco_04_exact_case_withheld() -> None:
    claim = (
        "As of July 25, 2026, Cisco's remaining performance obligations totaled "
        "$46,734 million, comprising $29,781 million of deferred revenue and "
        "$16,953 million of unbilled contract revenue."
    )
    evidence = (
        "[Table: Remaining Performance Obligations (RPO)] "
        "Col1: Deferred revenue................................................................ "
        "| Col2: $ | July 25, 2026: 29,781 $ | 26, 2025: 28,779\n"
        "[Table: Remaining Performance Obligations (RPO)] "
        "Col1: Unbilled contract revenue........................................................ "
        "| July 25, 2026: 16,953 | 26, 2025: 14,754"
    )
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
    assert result.detail is not None


def test_explicit_conflict_preserved_when_other_component_absent() -> None:
    claim = "Total = 500, A = 200, B = 300."
    evidence = "A = 150."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_entailment_guard_unchanged() -> None:
    assert entailment_guard("Total = 500.", "Total = 450.").reason_code == (
        "NUMERIC_QUANTITY_NOT_IN_EVIDENCE"
    )
    assert entailment_guard("Total = 500.", "Total = 500.").trusted is True


# ---------------------------------------------------------------------------
# Aggregation tests
# ---------------------------------------------------------------------------


def test_aggregation_withheld_contradiction_behaves_neutral_and_preserves_raw() -> None:
    obs = _obs("w1", "A = 200, B = 300.", e=0.03, c=0.91, n=0.06)
    outcome = aggregate_claim_verdict(
        "Total = 500, A = 200, B = 300.",
        [obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={
            "w1": "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        },
    )
    assert outcome.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert outcome.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert outcome.has_conflict is False
    assert len(outcome.stances) == 1
    stance = outcome.stances[0]
    assert stance.label is NLILabel.CONTRADICTION
    assert stance.effective_label is NLILabel.NEUTRAL
    assert stance.decisive is False
    assert stance.contradiction_withheld_reason == (
        "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
    )
    assert outcome.sources[0].neutral_windows == ("w1",)
    assert outcome.sources[0].contradiction_windows == ()


def test_aggregation_multiple_windows_withheld_does_not_mask_trusted_entailment() -> None:
    e_obs = _obs("w_e", "Total = 500, A = 200, B = 300.", e=0.92, c=0.03, n=0.05)
    c_obs = _obs(
        "w_c",
        "A = 200, B = 300.",
        e=0.04,
        c=0.90,
        n=0.06,
        chunk_index=1,
        sentence_indices=(0,),
    )
    outcome = aggregate_claim_verdict(
        "Total = 500, A = 200, B = 300.",
        [e_obs, c_obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={
            "w_c": "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        },
    )
    assert outcome.verdict is Verdict.SUPPORTED
    assert outcome.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert outcome.has_conflict is False
    by_id = {s.window_id: s for s in outcome.stances}
    assert by_id["w_c"].label is NLILabel.CONTRADICTION
    assert by_id["w_c"].effective_label is NLILabel.NEUTRAL
    assert by_id["w_c"].contradiction_withheld_reason == (
        "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
    )


def test_aggregation_multiple_windows_preserves_real_conflict_alongside_withheld() -> None:
    e_obs = _obs("w_e", "Total = 500, A = 200, B = 300.", e=0.92, c=0.03, n=0.05)
    withheld_obs = _obs(
        "w_wc",
        "A = 200, B = 300.",
        e=0.04,
        c=0.90,
        n=0.06,
        chunk_index=1,
        sentence_indices=(0,),
    )
    real_c_obs = _obs(
        "w_rc",
        "Total = 450.",
        e=0.03,
        c=0.93,
        n=0.04,
        chunk_index=2,
        sentence_indices=(0,),
    )
    outcome = aggregate_claim_verdict(
        "Total = 500, A = 200, B = 300.",
        [e_obs, withheld_obs, real_c_obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={
            "w_wc": "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        },
    )
    assert outcome.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert outcome.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert outcome.has_conflict is True
    assert outcome.conflicts[0].contradiction_windows == ("w_rc",)


# ---------------------------------------------------------------------------
# Pipeline and overlap-resolution integration tests
# ---------------------------------------------------------------------------


def test_pipeline_rw_csco_04_withheld_and_provenance_preserved() -> None:
    claim = (
        "As of July 25, 2026, Cisco's remaining performance obligations totaled "
        "$46,734 million, comprising $29,781 million of deferred revenue and "
        "$16,953 million of unbilled contract revenue."
    )
    passage = RetrievedPassage(
        text=(
            "[Table: Remaining Performance Obligations (RPO)] "
            "Col1: Deferred revenue................................................................ "
            "| Col2: $ | July 25, 2026: 29,781 $ | 26, 2025: 28,779\n"
            "[Table: Remaining Performance Obligations (RPO)] "
            "Col1: Unbilled contract revenue........................................................ "
            "| July 25, 2026: 16,953 | 26, 2025: 14,754"
        ),
        source_type="pdf",
        source_id="doc-csco",
        chunk_index=0,
        score=0.95,
        locator_type="page",
        locator={"page_number": 52},
    )
    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(lambda _c, _i: _scores(0.0348, 0.9041, 0.0611)),
    )
    response = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())
    assert response.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = response.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert len(atomic.evidence_items) >= 1
    assert any(
        ev.contradiction_withheld_reason == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        for ev in atomic.evidence_items
    )
    for ev in atomic.evidence_items:
        assert ev.nli_label is NLILabel.CONTRADICTION
        assert abs(ev.nli_scores.contradiction - 0.9041) < 1e-6
        assert ev.decisive is False
        assert ev.contradiction_withheld_reason is not None


def test_overlap_resolution_abstains_on_untrusted_merged_contradiction() -> None:
    # Three sentences in one chunk producing two overlapping windows:
    # Window (0, 1) entails Total = 500; Window (1, 2) explicitly conflicts with Total = 450.
    # When merged into (0, 1, 2), we force a fake period-mismatched claim/text scenario
    # by testing with a reporting period mismatch on the merged span.
    passage = RetrievedPassage(
        text=(
            "Acme reported revenue = 500 in FY2025. "
            "Acme updated its annual summary disclosure. "
            "Acme reported revenue = 450 in FY2024."
        ),
        source_type="pdf",
        source_id="doc-acme",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 3},
    )
    claim = "Acme reported revenue = 500 in FY2025."

    def scorer(_c: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.05, 0.91, 0.04)
        if "450" in item.text and "500" not in item.text:
            return _scores(0.04, 0.88, 0.08)
        return _scores(0.89, 0.05, 0.06)

    # First verify: for FY2025 claim vs FY2024-only window, contradiction is withheld
    # at normal NLI processing so no spurious overlap conflict is even formed!
    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer),
        enable_overlap_conflict_resolution=True,
    )
    response = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())
    atomic = response.claims[0].atomic_claims[0]
    assert atomic.has_conflict is False
    # And the FY2024-only contradiction window retained its raw label + reason.
    assert any(
        ev.nli_label is NLILabel.CONTRADICTION
        and ev.contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"
        for ev in atomic.evidence_items
    )


def test_overlap_resolution_records_abstained_untrusted_contradiction(
    monkeypatch: Any,
) -> None:
    """Directly verify the abstained_untrusted_contradiction branch on merged spans."""
    from app.services import verification_pipeline as vp
    from app.services.claim_reasoning import ContradictionGuardResult

    passage = RetrievedPassage(
        text=(
            "Datadog reported $1,050.1 million in fiscal 2025. "
            "Operating cash flow for Datadog was subsequently restated for fiscal 2025. "
            "In the audited restatement note for fiscal 2025, operating cash flow was $820.0 million."
        ),
        source_type="pdf",
        source_id="doc-overlap",
        chunk_index=0,
        score=0.90,
        locator_type="page",
        locator={"page_number": 1},
    )
    claim = "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025."

    def scorer(_c: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.05, 0.91, 0.04)
        if "$820.0 million" in item.text:
            return _scores(0.04, 0.89, 0.07)
        return _scores(0.90, 0.05, 0.05)

    real_guard = vp.contradiction_guard

    def fake_guard(claim_text: str, premise_text: str) -> ContradictionGuardResult:
        # Withhold only the merged 3-sentence span to exercise the branch.
        if "$1,050.1 million" in premise_text and "$820.0 million" in premise_text:
            return ContradictionGuardResult(
                False,
                "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS",
                "Simulated untrusted merged contradiction.",
            )
        return real_guard(claim_text, premise_text)

    monkeypatch.setattr(vp, "contradiction_guard", fake_guard)

    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer),
        enable_overlap_conflict_resolution=True,
    )
    response = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())
    atomic = response.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_untrusted_contradiction"
    assert atomic.overlap_resolutions[0].merged_nli_label is NLILabel.CONTRADICTION
    assert (
        "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        in atomic.overlap_resolutions[0].reason
    )


# ---------------------------------------------------------------------------
# E2-C1.1 adversarial regression tests
# ---------------------------------------------------------------------------


def test_adversarial_repeated_number_under_unrelated_metric_not_withheld() -> None:
    """Case 8b: repeated 200 under 'Operating income' must not match 'Unbilled revenue'."""
    claim = "Deferred revenue = 200, Unbilled revenue = 200, Total = 400."
    evidence = "Deferred revenue = 200, Operating income = 200."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is True
    assert result.reason_code is None


def test_adversarial_single_premise_value_cannot_match_two_claim_components() -> None:
    """One-to-one matching prevents one '200' from matching two claimed '200's."""
    claim = "Deferred revenue = 200, Unbilled revenue = 200, Total = 400."
    evidence = "Deferred revenue = 200."
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"


def test_adversarial_multi_year_claim_comparison_year_not_explicit_conflict() -> None:
    """Case 14: evidence for comparison year FY2024 must not conflict with FY2025 claim."""
    claim = "In FY2025, revenue was $500 million, compared to FY2024."
    evidence = "Revenue = $450 million in FY2024."
    # Check that FY2025 metric does NOT see FY2024 as an explicit conflict.
    from app.services.claim_reasoning import (
        _extract_metric_values,
        _extract_reporting_years,
        _has_explicit_metric_conflict,
    )

    ce, _ = _extract_metric_values(claim)
    pe, _ = _extract_metric_values(evidence)
    assert _has_explicit_metric_conflict(ce, pe, _extract_reporting_years(claim)) is None
    result = contradiction_guard(claim, evidence)
    assert result.trusted is False
    assert result.reason_code == "REPORTING_PERIOD_MISMATCH"
    assert result.detail is not None
    assert "2025" in result.detail and "2024" in result.detail


def test_adversarial_pipeline_period_mismatch_withheld_and_compound_rollup() -> None:
    """Explicit regression: genuinely mismatched FY2024 evidence is withheld and rolls up."""
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."
    passage = RetrievedPassage(
        text="In fiscal 2024, operating cash flow was $870.5 million.",
        source_type="pdf",
        source_id="doc-ddog",
        chunk_index=0,
        score=0.91,
        locator_type="page",
        locator={"page_number": 42},
    )
    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(lambda _c, _i: _scores(0.04, 0.89, 0.07)),
    )
    response = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())
    assert response.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    comp = response.claims[0]
    assert comp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = comp.atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert atomic.has_conflict is False
    assert atomic.has_disagreement is False
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.CONTRADICTION
    assert abs(ev.nli_scores.contradiction - 0.89) < 1e-6
    assert ev.decisive is False
    assert ev.contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"


# ---------------------------------------------------------------------------
# E2-C1.2 multi-period comparative claim regression tests (Cases A-F)
# ---------------------------------------------------------------------------

_MULTI_PERIOD_CLAIM = "In FY2025, revenue was $500M, compared with FY2024."
_MULTI_PERIOD_PIPELINE_CLAIM = "In FY2025, Acme reported revenue was $500M, compared with FY2024."


def _run_single_passage_pipeline(
    claim: str,
    evidence_text: str,
    scores: NLIScores,
    *,
    enable_overlap: bool = False,
) -> Any:
    passage = RetrievedPassage(
        text=evidence_text,
        source_type="pdf",
        source_id="doc-mp",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 10},
    )
    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(lambda _c, _i: scores),
        enable_overlap_conflict_resolution=enable_overlap,
    )
    return svc.verify_text(claim, policy=experimental_m16_aggregation_policy())


def test_e2c12_case_a_comparison_period_only_withheld() -> None:
    evidence = "FY2024 revenue was $450M."
    guard = contradiction_guard(_MULTI_PERIOD_CLAIM, evidence)
    assert guard.trusted is False
    assert guard.reason_code == "REPORTING_PERIOD_MISMATCH"
    assert guard.detail is not None and "2025" in guard.detail and "2024" in guard.detail

    # Aggregation: effective_label is NEUTRAL while raw label/scores stay intact.
    obs = _obs("w1", evidence, e=0.04, c=0.90, n=0.06)
    outcome = aggregate_claim_verdict(
        _MULTI_PERIOD_CLAIM,
        [obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={"w1": guard.reason_code},
    )
    assert outcome.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert outcome.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert outcome.stances[0].label is NLILabel.CONTRADICTION
    assert outcome.stances[0].effective_label is NLILabel.NEUTRAL
    assert outcome.stances[0].decisive is False

    # Normal pipeline path: atomic + compound rollup.
    pipe_evidence = "Acme reported FY2024 revenue was $450M."
    resp = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.04, 0.90, 0.06)
    )
    assert resp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    comp = resp.claims[0]
    assert comp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = comp.atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert atomic.has_conflict is False
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.CONTRADICTION
    assert abs(ev.nli_scores.contradiction - 0.90) < 1e-6
    assert ev.decisive is False
    assert ev.contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"


def test_e2c12_case_a_shorthand_comparison_period_withheld() -> None:
    claim = "FY2025 revenue = $500M, compared with FY2024"
    evidence = "FY2024 revenue = $450M"
    guard = contradiction_guard(claim, evidence)
    assert guard.trusted is False
    assert guard.reason_code == "REPORTING_PERIOD_MISMATCH"
    assert guard.detail is not None and "2025" in guard.detail and "2024" in guard.detail


def test_e2c12_case_b_primary_period_conflict_preserved() -> None:
    evidence = "FY2025 revenue was $450M."
    guard = contradiction_guard(_MULTI_PERIOD_CLAIM, evidence)
    assert guard.trusted is True
    assert guard.reason_code is None

    pipe_evidence = "Acme reported FY2025 revenue was $450M."
    resp = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.04, 0.90, 0.06)
    )
    assert resp.overall_verdict is Verdict.CONTRADICTED
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.CONTRADICTED
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.CONTRADICTION
    assert ev.contradiction_withheld_reason is None
    assert ev.decisive is True


def test_e2c12_case_c_both_periods_primary_matches_no_contradiction() -> None:
    from app.services.claim_reasoning import (
        _extract_metric_values,
        _has_explicit_metric_conflict,
    )

    evidence = "FY2024 = $450M; FY2025 = $500M."
    ce, _ = _extract_metric_values(_MULTI_PERIOD_CLAIM)
    pe, _ = _extract_metric_values(evidence)
    assert _has_explicit_metric_conflict(ce, pe, frozenset({2025})) is None

    # When NLI predicts entailment or neutral, no contradiction is inferred.
    pipe_evidence = "Acme reported revenue: FY2024 = $450M; FY2025 = $500M."
    resp_entail = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.91, 0.04, 0.05)
    )
    assert resp_entail.overall_verdict is Verdict.SUPPORTED
    assert resp_entail.claims[0].atomic_claims[0].has_conflict is False

    resp_neutral = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.10, 0.08, 0.82)
    )
    assert resp_neutral.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert resp_neutral.claims[0].atomic_claims[0].has_conflict is False


def test_e2c12_case_d_both_periods_primary_conflicts_preserved() -> None:
    evidence = "FY2024 = $450M; FY2025 = $450M."
    guard = contradiction_guard(_MULTI_PERIOD_CLAIM, evidence)
    assert guard.trusted is True
    assert guard.reason_code is None

    pipe_evidence = "Acme reported revenue: FY2024 = $450M; FY2025 = $450M."
    resp = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.04, 0.90, 0.06)
    )
    assert resp.overall_verdict is Verdict.CONTRADICTED
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.CONTRADICTED
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.CONTRADICTION
    assert ev.contradiction_withheld_reason is None
    assert ev.decisive is True


def test_e2c12_case_e_unscoped_evidence_policy_preserved() -> None:
    """Updated under E2-D2 Req 3: unscoped evidence cannot contradict a period-specific claim."""
    evidence = "Revenue = $450M."
    guard = contradiction_guard(_MULTI_PERIOD_CLAIM, evidence)
    assert guard.trusted is False
    assert guard.reason_code == "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"

    # Aggregation: withheld contradiction becomes NEUTRAL while raw label/scores stay intact.
    obs = _obs("w1", evidence, e=0.04, c=0.90, n=0.06)
    outcome = aggregate_claim_verdict(
        _MULTI_PERIOD_CLAIM,
        [obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={"w1": guard.reason_code},
    )
    assert outcome.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert outcome.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert outcome.stances[0].label is NLILabel.CONTRADICTION
    assert outcome.stances[0].effective_label is NLILabel.NEUTRAL
    assert outcome.stances[0].contradiction_withheld_reason == (
        "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"
    )
    assert outcome.stances[0].decisive is False

    # Pipeline path: unscoped evidence never yields CONTRADICTED against FY2025 claim.
    pipe_claim = "In FY2025, revenue was $500M, compared with FY2024."
    pipe_evidence = "In this summary, revenue was $450M, compared with prior revenue."
    resp = _run_single_passage_pipeline(
        pipe_claim, pipe_evidence, _scores(0.04, 0.90, 0.06)
    )
    assert resp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = resp.claims[0].atomic_claims[0]
    if atomic.evidence_items:
        ev = atomic.evidence_items[0]
        assert ev.nli_label is NLILabel.CONTRADICTION
        assert ev.contradiction_withheld_reason == "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"
        assert ev.decisive is False


def test_e2c12_case_f_disjoint_other_year_withheld() -> None:
    evidence = "FY2023 revenue was $450M."
    guard = contradiction_guard(_MULTI_PERIOD_CLAIM, evidence)
    assert guard.trusted is False
    assert guard.reason_code == "REPORTING_PERIOD_MISMATCH"
    assert guard.detail is not None
    assert "2025" in guard.detail and "2023" in guard.detail
    assert "2024" not in guard.detail

    # Aggregation: effective_label is NEUTRAL while raw label/scores stay intact.
    obs = _obs("w1", evidence, e=0.04, c=0.90, n=0.06)
    outcome = aggregate_claim_verdict(
        _MULTI_PERIOD_CLAIM,
        [obs],
        policy=experimental_m16_aggregation_policy(),
        untrusted_contradiction_windows={"w1": guard.reason_code},
    )
    assert outcome.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert outcome.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert outcome.stances[0].label is NLILabel.CONTRADICTION
    assert outcome.stances[0].effective_label is NLILabel.NEUTRAL
    assert outcome.stances[0].decisive is False

    # Pipeline path: disjoint FY2023 passage never yields CONTRADICTED.
    pipe_evidence = "Acme reported FY2023 revenue was $450M, compared with prior period reported revenue."
    resp = _run_single_passage_pipeline(
        _MULTI_PERIOD_PIPELINE_CLAIM, pipe_evidence, _scores(0.04, 0.90, 0.06)
    )
    assert resp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.has_conflict is False
    for ev in atomic.evidence_items:
        assert ev.nli_label is NLILabel.CONTRADICTION
        assert ev.contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"
        assert ev.decisive is False


def test_e2c12_multi_period_overlap_path_prevents_false_conflict() -> None:
    """Overlap-resolution path: FY2024-only window is withheld before conflict forms."""
    passage = RetrievedPassage(
        text=(
            "In FY2025, Acme reported revenue was $500M. "
            "Management discussed Acme revenue disclosures. "
            "Acme reported FY2024 revenue was $450M."
        ),
        source_type="pdf",
        source_id="doc-mp-overlap",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 4},
    )

    def scorer(_c: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.05, 0.91, 0.04)
        if "$450M" in item.text and "$500M" not in item.text:
            return _scores(0.04, 0.89, 0.07)
        return _scores(0.90, 0.05, 0.05)

    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer),
        enable_overlap_conflict_resolution=True,
    )
    resp = svc.verify_text(
        _MULTI_PERIOD_PIPELINE_CLAIM, policy=experimental_m16_aggregation_policy()
    )
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.has_conflict is False
    assert any(
        ev.nli_label is NLILabel.CONTRADICTION
        and ev.contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"
        and ev.decisive is False
        for ev in atomic.evidence_items
    )


def test_e2c12_multi_period_overlap_merged_abstained_untrusted_contradiction(
    monkeypatch: Any,
) -> None:
    """Directly verify overlap-merged abstention when merged text is FY2024-only."""
    from app.services import verification_pipeline as vp
    from app.services.claim_reasoning import ContradictionGuardResult

    passage = RetrievedPassage(
        text=(
            "Acme reported $500M in FY2025, compared with FY2024. "
            "Revenue was subsequently restated for FY2025, compared with FY2024. "
            "In the audited restatement note, Acme reported revenue was $450M."
        ),
        source_type="pdf",
        source_id="doc-mp-merged",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 5},
    )
    claim = "Acme reported revenue of $500M in FY2025, compared with FY2024."

    def scorer(_c: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.05, 0.91, 0.04)
        if "$450M" in item.text:
            return _scores(0.04, 0.89, 0.07)
        return _scores(0.90, 0.05, 0.05)

    real_guard = vp.contradiction_guard

    def fake_guard(claim_text: str, premise_text: str) -> ContradictionGuardResult:
        # Allow the initial FY2024 window through so overlap merging is exercised,
        # then let the real guard run on the merged span with comparison-only period.
        if "$450M" in premise_text and "$500M" not in premise_text:
            return ContradictionGuardResult(True)
        if "$500M" in premise_text and "$450M" in premise_text:
            return real_guard(claim_text, "FY2024 revenue was $450M.")
        return real_guard(claim_text, premise_text)

    monkeypatch.setattr(vp, "contradiction_guard", fake_guard)

    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer),
        enable_overlap_conflict_resolution=True,
    )
    resp = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert len(atomic.overlap_resolutions) == 1
    rec = atomic.overlap_resolutions[0]
    assert rec.status == "abstained_untrusted_contradiction"
    assert rec.merged_nli_label is NLILabel.CONTRADICTION
    assert "REPORTING_PERIOD_MISMATCH" in rec.reason


def test_e2c12_multi_assertion_claim_preserves_both_years() -> None:
    """When both FY2025 and FY2024 have asserted values, FY2024 conflict stays eligible."""
    claim = "In FY2025, revenue was $500M, and in FY2024, revenue was $450M."
    evidence = "FY2024 revenue was $400M."
    guard = contradiction_guard(claim, evidence)
    assert guard.trusted is True
    assert guard.reason_code is None


# ---------------------------------------------------------------------------
# E2-D1: D1-B Pipe-table numeric extraction
# ---------------------------------------------------------------------------


def test_d1b_pipe_table_preserves_values_after_coln_prefix_removal() -> None:
    from app.services.claim_reasoning import _extract_pipe_row_entries

    row = (
        "Col1: Net cash provided by operating activities | "
        "Year Ended December 31,: 2,590.6 | Col3: $ 2,258.1 | Col4: $ 1,935.5"
    )
    entries, scoped_qs = _extract_pipe_row_entries(row)
    assert [(q.value, q.kind, sorted(y)) for q, y in scoped_qs] == [
        (2590.6, "", []),
        (2258.1, "$", []),
        (1935.5, "$", []),
    ]
    assert [e.metric for e in entries] == [
        "net cash provided operating activities",
        "net cash provided operating activities",
        "net cash provided operating activities",
    ]
    assert all(e.years == frozenset() for e in entries)


def test_d1b_pipe_table_parentheses_empty_headers_and_prefix_only_cells() -> None:
    from app.services.claim_reasoning import _extract_pipe_row_entries

    row_txn = (
        "Col1: Dividends paid | For Years Ended December: (4,999) | "
        "Col5: (4,795) | 31,: (4,557)"
    )
    entries_txn, qs_txn = _extract_pipe_row_entries(row_txn)
    assert [q.value for q, _ in qs_txn] == [4999.0, 4795.0, 4557.0]
    assert all(y == frozenset() for _, y in qs_txn)
    assert all(e.metric == "dividends paid" for e in entries_txn)

    # Headerless first cell and structural-only cells must never invent metric labels.
    row_headerless = "Col1: | Col3: $ 2,258.1 | Col4: | Col5: (4,795) | Col6: Col7:"
    entries_hl, qs_hl = _extract_pipe_row_entries(row_headerless)
    assert entries_hl == []
    assert [(q.value, q.kind, sorted(y)) for q, y in qs_hl] == [
        (2258.1, "$", []),
        (4795.0, "", []),
    ]

    # Numeric-only first cell with ColN: prefix keeps value without inventing label.
    row_num_first = "Col3: $ 2,258.1 | Col4: $ 1,935.5 | : 123.4"
    entries_nf, qs_nf = _extract_pipe_row_entries(row_num_first)
    assert entries_nf == []
    assert [(q.value, q.kind, sorted(y)) for q, y in qs_nf] == [
        (2258.1, "$", []),
        (1935.5, "$", []),
        (123.4, "", []),
    ]


def test_d1b_pipe_table_preserves_explicit_year_and_genuine_contradiction() -> None:
    from app.services.claim_reasoning import _extract_pipe_row_entries

    row = "Col1: Revenue | Col2: FY2025: $ 450 | Col3: FY2024: $ 420 | Col4: $ 390"
    entries, qs = _extract_pipe_row_entries(row)
    assert [(q.value, q.kind, sorted(y)) for q, y in qs] == [
        (450.0, "$", [2025]),
        (420.0, "$", [2024]),
        (390.0, "$", []),
    ]
    assert len(entries) == 3
    assert contradiction_guard("Revenue = $500 in FY2025.", row).trusted is True


# ---------------------------------------------------------------------------
# E2-D1: D1-C Sentence, date, and reporting-year scoping
# ---------------------------------------------------------------------------


def test_d1c_rw_ftnt03_no_cross_sentence_leak_and_expiration_distinguished() -> None:
    from app.services.claim_reasoning import (
        _extract_metric_values,
        _term_expiration_spans,
    )

    text = (
        "From 2016 through 2024, our board approved increases to the Repurchase Program "
        "and extended its term to February 28, 2026. "
        "In August 2025, our board approved a $1.0 billion increase, bringing the "
        "aggregate authorization to $9.25 billion through February 28, 2027."
    )
    exp_dates = [sp[2] for sp in _term_expiration_spans(text)]
    assert exp_dates == ["February 28, 2026", "February 28, 2027"]

    _, scoped_qs = _extract_metric_values(text)
    assert [(q.value, q.kind, sorted(y)) for q, y in scoped_qs] == [
        (1_000_000_000.0, "$", [2025]),
        (9_250_000_000.0, "$", [2025]),
    ]

    # With _VAL_OF_METRIC_RE match present (exact E2-B1 window structure), action date
    # and term expiration date are both recorded separately on _MetricValue.
    ev_text = (
        "From 2016 through 2024, our board of directors approved increases to our "
        "Repurchase Program by various amounts and extended the term of the Repurchase "
        "Program to February 28, 2026. "
        "In August 2025, our board of directors approved a $1.0 billion increase in the "
        "authorized stock repurchase amount under the Repurchase Program and extended "
        "the term of the Repurchase Program to February 28, 2027, bringing the aggregate "
        "amount authorized for repurchases to $9.25 billion of our outstanding common "
        "stock through February 28, 2027."
    )
    entries, ev_qs = _extract_metric_values(ev_text)
    assert [(q.value, q.kind, sorted(y)) for q, y in ev_qs] == [
        (1_000_000_000.0, "$", [2025]),
        (9_250_000_000.0, "$", [2025]),
    ]
    assert len(entries) == 1
    assert entries[0].quantity.value == 9_250_000_000.0
    assert entries[0].years == frozenset({2025})
    assert entries[0].date == "August 2025"
    assert entries[0].expiration_date == "February 28, 2027"


def test_d1c_dates_with_and_without_commas_parentheses_and_multiple_dates() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    # Date with comma does not split and leak day number.
    entries_1, qs_1 = _extract_metric_values("As of December 31, 2025, revenue was $500 million.")
    assert [(q.value, sorted(y)) for q, y in qs_1] == [(500_000_000.0, [2025])]
    assert entries_1[0].date == "December 31, 2025"

    # Date without comma.
    entries_2, qs_2 = _extract_metric_values("As of December 31 2025, revenue was $500 million.")
    assert [(q.value, sorted(y)) for q, y in qs_2] == [(500_000_000.0, [2025])]
    assert entries_2[0].date == "December 31 2025"

    # Parenthesized date.
    _, qs_3 = _extract_metric_values("Revenue was $500 million (February 28, 2026).")
    assert [(q.value, sorted(y)) for q, y in qs_3] == [(500_000_000.0, [2026])]

    # Multiple sentences with distinct years never bleed across boundaries.
    _, qs_4 = _extract_metric_values(
        "In 2024, revenue was $400 million. Revenue was $500 million."
    )
    assert [(q.value, sorted(y)) for q, y in qs_4] == [
        (400_000_000.0, [2024]),
        (500_000_000.0, []),
    ]

    # Multiple dates inside one sentence stay scoped to their clauses.
    _, qs_5 = _extract_metric_values(
        "In August 2025, approved $1.0 billion, and in January 2026, approved $2.0 billion."
    )
    assert [(q.value, sorted(y)) for q, y in qs_5] == [
        (1_000_000_000.0, [2025]),
        (2_000_000_000.0, [2026]),
    ]

    # Expiration-only year does not get assigned as reporting year.
    _, qs_6 = _extract_metric_values(
        "Aggregate authorization is $9.25 billion through February 28, 2027."
    )
    assert [(q.value, sorted(y)) for q, y in qs_6] == [(9_250_000_000.0, [])]


# ---------------------------------------------------------------------------
# E2-D1: D1-D Conservative metric-label canonicalization
# ---------------------------------------------------------------------------


def test_d1d_conservative_metric_label_canonicalization() -> None:
    from app.services.claim_reasoning import _canonicalize_metric_label

    # Equivalent modifier orderings & punctuation.
    assert _canonicalize_metric_label("non-gaap free cash flow") == (
        _canonicalize_metric_label("free cash flow (non-GAAP)")
    )
    assert _canonicalize_metric_label("non-gaap free cash flow") == (
        _canonicalize_metric_label("free cash flow non-gaap")
    )
    assert _canonicalize_metric_label("non-gaap free cash flow") == (
        _canonicalize_metric_label("Free Cash Flow-Non-GAAP")
    )
    assert _canonicalize_metric_label("non-gaap free cash flow") == "non-gaap free cash flow"

    # Trailing reporting-year metadata removed only when metric precedes it.
    assert _canonicalize_metric_label("dividends paid 2025") == "dividends paid"
    assert _canonicalize_metric_label("revenue FY2025") == "revenue"
    assert _canonicalize_metric_label("free cash flow (non-GAAP) 2025") == "non-gaap free cash flow"
    assert _canonicalize_metric_label("2025") == "2025"

    # Arbitrary word permutations and relational terms remain distinct.
    assert _canonicalize_metric_label("cost of revenue") != _canonicalize_metric_label("revenue cost")
    assert _canonicalize_metric_label("cost of revenue") == "cost of revenue"
    assert _canonicalize_metric_label("cash flow from operations") == "cash flow from operations"
    assert _canonicalize_metric_label("net income") != _canonicalize_metric_label("operating income")
    assert _canonicalize_metric_label("free cash flow") != _canonicalize_metric_label(
        "non-GAAP free cash flow"
    )
    assert _canonicalize_metric_label("income excluding items") != _canonicalize_metric_label(
        "income items"
    )


def test_d1d_explicit_conflict_and_label_mismatch_honor_canonicalization() -> None:
    from app.services.claim_reasoning import (
        Quantity,
        _MetricValue,
        _has_explicit_metric_conflict,
    )

    q_match = Quantity(2211.8, "$", False, 0, 7, 1, 0.1)
    q_diff = Quantity(1879.2, "$", False, 0, 7, 1, 0.1)

    ce = [_MetricValue("non-gaap free cash flow", q_match, frozenset({2025}))]
    pe_diff = [_MetricValue("free cash flow (non-GAAP)", q_diff, frozenset({2025}))]
    conflict = _has_explicit_metric_conflict(ce, pe_diff, frozenset({2025}))
    assert conflict is not None and conflict.quantity.value == 1879.2

    # Matching component with equivalent non-GAAP ordering does NOT trigger false label mismatch.
    claim = "non-GAAP free cash flow = 2,211.8, operating cash flow = 2,590.6."
    evidence = "free cash flow (non-GAAP) = 2,211.8."
    guard = contradiction_guard(claim, evidence)
    assert guard.trusted is False
    assert guard.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"

    # Genuinely different metrics sharing a number still block withholding.
    claim_diff = "cost of revenue = 200, unbilled revenue = 200, total = 400."
    evidence_diff = "cost of revenue = 200, revenue cost = 200."
    assert contradiction_guard(claim_diff, evidence_diff).trusted is True


# ---------------------------------------------------------------------------
# E2-D1.1: Correctness repairs regression tests
# ---------------------------------------------------------------------------


def test_e2d11_defect1_path_a_unscoped_cell_cannot_establish_period_conflict() -> None:
    """Path A: unscoped pipe cell must not conflict with a year-scoped claim."""
    from app.services.claim_reasoning import (
        _extract_metric_values,
        _extract_pipe_row_entries,
        _has_explicit_metric_conflict,
        _period_compatible,
    )

    assert _period_compatible(frozenset(), frozenset({2025})) is False
    assert _period_compatible(frozenset(), frozenset()) is True
    assert _period_compatible(frozenset({2025}), frozenset()) is True
    assert _period_compatible(frozenset({2025}), frozenset({2025})) is True
    assert _period_compatible(frozenset({2024}), frozenset({2025})) is False

    # Headerless cells stay unscoped (never assigned guessed years).
    hl_entries, hl_qs = _extract_pipe_row_entries("Col1: Deferred revenue | Col2: 150")
    assert hl_entries[0].years == frozenset()
    assert hl_qs[0][1] == frozenset()

    claim = "In FY2025, Deferred revenue = 200, Unbilled revenue = 300, Total = 500."
    evidence_unscoped_conflict = (
        "Col1: Deferred revenue | Col2: 150\n"
        "Col1: Unbilled revenue | FY2025: 300\n"
        "Col1: Total | FY2025: 500"
    )
    ce, _ = _extract_metric_values(claim)
    pe, _ = _extract_metric_values(evidence_unscoped_conflict)
    assert any(e.metric == "deferred revenue" for e in ce)
    assert any(e.metric == "deferred revenue" and e.years == frozenset() for e in pe)
    assert _has_explicit_metric_conflict(ce, pe, frozenset({2025})) is None

    guard = contradiction_guard(claim, evidence_unscoped_conflict)
    assert guard.trusted is False
    assert guard.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"

    # Positive control: explicitly FY2025-scoped conflicting cell stays trusted.
    evidence_scoped_conflict = (
        "Col1: Deferred revenue | FY2025: 150\n"
        "Col1: Unbilled revenue | FY2025: 300\n"
        "Col1: Total | FY2025: 500"
    )
    pe_pos, _ = _extract_metric_values(evidence_scoped_conflict)
    conflict_pos = _has_explicit_metric_conflict(ce, pe_pos, frozenset({2025}))
    assert conflict_pos is not None and conflict_pos.quantity.value == 150.0
    assert contradiction_guard(claim, evidence_scoped_conflict).trusted is True


def test_e2d11_defect1_path_b_unscoped_value_cannot_satisfy_period_claim() -> None:
    """Path B: unscoped matching value must not satisfy a period-specific claim quantity."""
    claim = "In FY2025, Total = 500, Deferred revenue = 200, Unbilled revenue = 300."

    # Unscoped Total = 500 must not suppress MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS.
    ev_unscoped_total = (
        "Col1: Deferred revenue | FY2025: 200\n"
        "Col1: Unbilled revenue | FY2025: 300\n"
        "Col1: Total | Col2: 500"
    )
    res_total = contradiction_guard(claim, ev_unscoped_total)
    assert res_total.trusted is False
    assert res_total.reason_code == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"

    # Unscoped Unbilled revenue = 300 and Total = 500 must not suppress PARTIAL_EVIDENCE_NO_CONFLICT.
    ev_unscoped_comp = (
        "Col1: Deferred revenue | FY2025: 200\n"
        "Col1: Unbilled revenue | Col2: 300\n"
        "Col1: Total | Col2: 500"
    )
    res_comp = contradiction_guard(claim, ev_unscoped_comp)
    assert res_comp.trusted is False
    assert res_comp.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"

    # Positive controls: explicitly scoped match works; genuinely unscoped claim preserved.
    ev_scoped_all = (
        "Col1: Deferred revenue | FY2025: 200\n"
        "Col1: Unbilled revenue | FY2025: 300\n"
        "Col1: Total | FY2025: 500"
    )
    assert contradiction_guard(claim, ev_scoped_all).trusted is True

    unscoped_claim = "Total = 500, Deferred revenue = 200, Unbilled revenue = 300."
    ev_unscoped_both = (
        "Col1: Deferred revenue | Col2: 200\n"
        "Col1: Unbilled revenue | Col2: 300"
    )
    res_unscoped = contradiction_guard(unscoped_claim, ev_unscoped_both)
    assert res_unscoped.trusted is False
    assert res_unscoped.reason_code == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
    assert contradiction_guard("Total = 500.", "Col1: Total | Col2: 450").trusted is True


def test_e2d11_defect1_path_c_unscoped_extra_cannot_suppress_safeguards() -> None:
    """Path C: unscoped extra cells must not enter unmatched_premise and suppress guards."""
    claim_rpo = (
        "As of July 25, 2026, remaining performance obligations totaled "
        "$46,734 million, comprising $29,781 million of deferred revenue and "
        "$16,953 million of unbilled contract revenue."
    )
    ev_rpo_unscoped_extras = (
        "[Table: RPO] Col1: Deferred revenue | July 25, 2026: 29,781 | Col3: $ 28,779\n"
        "[Table: RPO] Col1: Unbilled contract revenue | July 25, 2026: 16,953 | Col3: $ 14,754"
    )
    res_rpo = contradiction_guard(claim_rpo, ev_rpo_unscoped_extras)
    assert res_rpo.trusted is False
    assert res_rpo.reason_code == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"

    # Partial evidence with an unscoped extra cell still withholds.
    claim_partial = "In FY2025, Total = 500, A = 200, B = 300."
    ev_partial_unscoped_extra = "Col1: A | FY2025: 200 | Col3: 999"
    res_partial = contradiction_guard(claim_partial, ev_partial_unscoped_extra)
    assert res_partial.trusted is False
    assert res_partial.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"

    # Positive control: an explicitly same-year extra value blocks withholding.
    ev_rpo_same_year_extra = (
        "[Table: RPO] Col1: Deferred revenue | July 25, 2026: 29,781\n"
        "[Table: RPO] Col1: Unbilled contract revenue | July 25, 2026: 16,953\n"
        "[Table: RPO] Col1: Other obligations | July 25, 2026: 9,999"
    )
    assert contradiction_guard(claim_rpo, ev_rpo_same_year_extra).trusted is True

    # Pipeline check: raw NLI label, scores, and provenance stay untouched.
    passage = RetrievedPassage(
        text=ev_rpo_unscoped_extras,
        source_type="pdf",
        source_id="doc-rpo-d11",
        chunk_index=0,
        score=0.94,
        locator_type="page",
        locator={"page_number": 52},
    )
    svc = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(lambda _c, _i: _scores(0.03, 0.91, 0.06)),
    )
    resp = svc.verify_text(claim_rpo, policy=experimental_m16_aggregation_policy())
    assert resp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = resp.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONTRADICTION_NOT_TRUSTED
    assert any(
        ev.contradiction_withheld_reason == "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS"
        for ev in atomic.evidence_items
    )
    for ev in atomic.evidence_items:
        assert ev.nli_label is NLILabel.CONTRADICTION
        assert abs(ev.nli_scores.contradiction - 0.91) < 1e-6
        assert ev.decisive is False


def test_e2d11_defect2_expiration_and_date_excluded_from_metric_labels() -> None:
    """Expiration cues and date expressions must not enter _MetricValue.metric or duplicate."""
    from app.services.claim_reasoning import _extract_metric_values

    e1, _ = _extract_metric_values(
        "$9.25 billion of our outstanding common stock through February 28, 2027"
    )
    assert [(e.metric, e.quantity.value, e.expiration_date) for e in e1] == [
        ("outstanding common stock", 9_250_000_000.0, "February 28, 2027")
    ]

    e2, _ = _extract_metric_values("$500 million of common stock maturing June 30, 2028")
    assert [(e.metric, e.quantity.value, e.expiration_date) for e in e2] == [
        ("common stock", 500_000_000.0, "June 30, 2028")
    ]

    e3, _ = _extract_metric_values("Revenue of $500 million for February 28, 2027")
    assert [(e.metric, e.quantity.value, sorted(e.years), e.date, e.expiration_date) for e in e3] == [
        ("revenue", 500_000_000.0, [2027], "February 28, 2027", None)
    ]

    # Standalone date after "for" produces no bogus metric entry.
    e_only_date, _ = _extract_metric_values("$500 million for February 28, 2027")
    assert e_only_date == []

    # Ambiguous multi-quantity clause leaves expiration_date unassigned.
    e_ambig, _ = _extract_metric_values(
        "In August 2025, our board authorized $1.0 billion in cash and "
        "$9.25 billion of common stock maturing June 30, 2028."
    )
    assert [(e.metric, e.quantity.value, e.expiration_date) for e in e_ambig] == [
        ("cash", 1_000_000_000.0, None),
        ("common stock", 9_250_000_000.0, None),
    ]

    # Exact RW-FTNT-03 metric label is clean and retains unambiguous expiration date.
    ev_ftnt03 = (
        "From 2016 through 2024, our board of directors approved increases to our "
        "Repurchase Program by various amounts and extended the term of the Repurchase "
        "Program to February 28, 2026. "
        "In August 2025, our board of directors approved a $1.0 billion increase in the "
        "authorized stock repurchase amount under the Repurchase Program and extended "
        "the term of the Repurchase Program to February 28, 2027, bringing the aggregate "
        "amount authorized for repurchases to $9.25 billion of our outstanding common "
        "stock through February 28, 2027."
    )
    e_ftnt03, _ = _extract_metric_values(ev_ftnt03)
    assert len(e_ftnt03) == 1
    assert e_ftnt03[0].metric == "outstanding common stock"
    assert e_ftnt03[0].quantity.value == 9_250_000_000.0
    assert e_ftnt03[0].years == frozenset({2025})
    assert e_ftnt03[0].date == "August 2025"
    assert e_ftnt03[0].expiration_date == "February 28, 2027"


# ---------------------------------------------------------------------------
# E2-D2: Metric/period-aligned contradiction trust & rounding equivalence
# ---------------------------------------------------------------------------


def test_e2d2_same_metric_same_period_genuine_conflict_trusted() -> None:
    claim = "In FY2025, revenue was $500 million."
    evidence = "In FY2025, revenue was $450 million."
    res = contradiction_guard(claim, evidence)
    assert res.trusted is True
    assert res.reason_code is None


def test_e2d2_same_metric_different_period_withheld() -> None:
    claim = "In FY2025, revenue was $500 million."
    evidence = "In FY2024, revenue was $450 million."
    res = contradiction_guard(claim, evidence)
    assert res.trusted is False
    assert res.reason_code == "REPORTING_PERIOD_MISMATCH"


def test_e2d2_different_metric_same_period_withheld() -> None:
    claim = "In FY2025, operating cash flow was $2,590.6 million."
    evidence = "In FY2025, total revenue was $6.80 billion and net income was $1.85 billion."
    res = contradiction_guard(claim, evidence)
    assert res.trusted is False
    assert res.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d2_same_metric_same_period_rounding_equivalent_withheld() -> None:
    # $5.00B vs $4,999M (diff = $1M <= $5M half-step of $5.00B).
    r1 = contradiction_guard(
        "In 2025, dividends paid were $4,999 million.",
        "In 2025, dividends paid were $5.00 billion.",
    )
    assert r1.trusted is False
    assert r1.reason_code == "ROUNDING_EQUIVALENT_VALUES"

    # $1.48B vs $1,477M (diff = $3M <= $5M half-step of $1.48B).
    r2 = contradiction_guard(
        "In 2025, share repurchases were $1,477 million.",
        "In 2025, share repurchases were $1.48 billion.",
    )
    assert r2.trusted is False
    assert r2.reason_code == "ROUNDING_EQUIVALENT_VALUES"

    # entailment_guard must NOT become more permissive as a side effect.
    eg = entailment_guard(
        "In 2025, dividends paid were $4,999 million.",
        "In 2025, dividends paid were $5.00 billion.",
    )
    assert eg.trusted is False
    assert eg.reason_code == "NUMERIC_QUANTITY_NOT_IN_EVIDENCE"


def test_e2d2_same_metric_same_period_just_outside_rounding_tolerance_trusted() -> None:
    # $5.00B vs $4,994M (diff = $6M > $5M half-step).
    r1 = contradiction_guard(
        "In 2025, dividends paid were $4,994 million.",
        "In 2025, dividends paid were $5.00 billion.",
    )
    assert r1.trusted is True
    assert r1.reason_code is None

    # $1.48B vs $1,474M (diff = $6M > $5M half-step).
    r2 = contradiction_guard(
        "In 2025, share repurchases were $1,474 million.",
        "In 2025, share repurchases were $1.48 billion.",
    )
    assert r2.trusted is True
    assert r2.reason_code is None


def test_e2d2_unscoped_evidence_against_period_claim_withheld() -> None:
    claim = "In FY2025, operating cash flow was $2,590.6 million."
    ev_pipe = (
        "Col1: Net cash provided by operating activities | "
        "Year Ended December 31,: 2,590.6 | Col3: $ 2,258.1"
    )
    r_pipe = contradiction_guard(claim, ev_pipe)
    assert r_pipe.trusted is False
    assert r_pipe.reason_code == "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"

    r_bare = contradiction_guard("Revenue was $500 million in FY2025.", "Col1: Revenue | 450")
    assert r_bare.trusted is False
    assert r_bare.reason_code == "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"


def test_e2d2_multiple_metrics_and_quantities_in_one_table() -> None:
    table = (
        "[Table: Summary] Col1: Revenue | FY2025: $ 500 | FY2024: $ 450\n"
        "[Table: Summary] Col1: Operating income | FY2025: $ 120 | FY2024: $ 100\n"
        "[Table: Summary] Col1: Free cash flow | FY2025: $ 80 | FY2024: $ 70"
    )
    # Same-metric, same-period genuine conflict on Operating income stays trusted.
    assert contradiction_guard("In FY2025, operating income was $150.", table).trusted is True
    # Unrelated metric (Capital expenditures) is withheld.
    r_unrelated = contradiction_guard("In FY2025, capital expenditures were $40.", table)
    assert r_unrelated.trusted is False
    assert r_unrelated.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d2_repeated_metrics_across_adjacent_periods_no_comparison_bleed() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    ev = (
        "Dividends paid in 2025 were $5.00 billion compared with $4.80 billion in 2024. "
        "We used $1.48 billion to repurchase 8.5 million shares compared with "
        "$929 million used in 2024 to repurchase 4.7 million shares."
    )
    entries, qs = _extract_metric_values(ev)
    assert [(e.metric, e.quantity.value, sorted(e.years)) for e in entries] == [
        ("dividends paid", 5_000_000_000.0, [2025]),
    ]
    by_val = {q.value: sorted(y) for q, y in qs}
    assert by_val[5_000_000_000.0] == [2025]
    assert by_val[4_800_000_000.0] == [2024]
    assert by_val[1_480_000_000.0] == []  # unscoped, never mislabeled 2024
    assert by_val[929_000_000.0] == [2024]

    # Rounded-equivalent 2025 dividends paid vs 2024 comparison value does not conflict.
    res = contradiction_guard(
        "In 2025, dividends paid were $4,999 million.",
        "Dividends paid in 2025 were $5.00 billion compared with $4.80 billion in 2024.",
    )
    assert res.trusted is False
    assert res.reason_code == "ROUNDING_EQUIVALENT_VALUES"


def test_e2d2_ambiguous_metric_labels_abstain_conservatively() -> None:
    # Distinct modifiers/qualifiers must not be silently equated.
    r1 = contradiction_guard(
        "In FY2025, revenue was $500 million.",
        "In FY2025, net revenue was $450 million.",
    )
    assert r1.trusted is False
    assert r1.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    r2 = contradiction_guard(
        "In FY2025, operating cash flow was $1,050.1 million.",
        "In FY2025, restated operating cash flow was $870.5 million.",
    )
    assert r2.trusted is False
    assert r2.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d2_rw_ftnt01_and_rw_ftnt03_e2b1_trace_repairs() -> None:
    # RW-FTNT-01 p8: unrelated revenue/net income vs operating cash flow/FCF.
    claim_ftnt01 = (
        "For the year ended December 31, 2025, Fortinet reported net cash provided "
        "by operating activities of $2,590.6 million and non-GAAP free cash flow of "
        "$2,211.8 million."
    )
    ev_ftnt01_p8 = (
        "During the year ended December 31, 2025, we generated total revenue of "
        "$6.80 billion and net income of $1.85 billion."
    )
    r_ftnt01 = contradiction_guard(claim_ftnt01, ev_ftnt01_p8)
    assert r_ftnt01.trusted is False
    assert r_ftnt01.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    # RW-FTNT-03 p117: expiration date February 28, 2026 must not mask period mismatch.
    claim_ftnt03 = (
        "In January 2026, Fortinet's board of directors approved a $1.0 billion "
        "increase in the authorized stock repurchase amount under the Repurchase "
        "Program, raising the aggregate authorization to $10.25 billion through "
        "February 28, 2027."
    )
    ev_ftnt03_p117 = (
        "From 2016 through 2024, our board of directors approved increases to our "
        "Repurchase Program by various amounts and extended the term of the Repurchase "
        "Program to February 28, 2026. In August 2025, our board of directors approved "
        "a $1.0 billion increase in the authorized stock repurchase amount under the "
        "Repurchase Program and extended the term of the Repurchase Program to "
        "February 28, 2027, bringing the aggregate amount authorized for repurchases "
        "to $9.25 billion of our outstanding common stock through February 28, 2027."
    )
    r_ftnt03 = contradiction_guard(claim_ftnt03, ev_ftnt03_p117)
    assert r_ftnt03.trusted is False
    assert r_ftnt03.reason_code == "REPORTING_PERIOD_MISMATCH"


def test_e2d2_overlap_merged_path_rounding_unrelated_and_genuine_conflict() -> None:
    # 1. Rounding-equivalent contradiction is withheld before overlap conflict forms.
    claim_round = "In 2025, Acme reported dividends paid of $4,999 million."
    passage_round = RetrievedPassage(
        text=(
            "In 2025, Acme reported dividends paid of $4,999 million. "
            "Dividends paid were subsequently discussed in 2025. "
            "In 2025, Acme reported dividends paid of $5.00 billion."
        ),
        source_type="pdf",
        source_id="doc-d2-round",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 2},
    )

    def scorer_round(_c: str, item: EvidenceItem) -> NLIScores:
        if "$5.00 billion" in item.text and "$4,999 million" not in item.text:
            return _scores(0.04, 0.91, 0.05)
        return _scores(0.90, 0.05, 0.05)

    svc_round = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage_round]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer_round),
        enable_overlap_conflict_resolution=True,
    )
    resp_round = svc_round.verify_text(claim_round, policy=experimental_m16_aggregation_policy())
    atomic_round = resp_round.claims[0].atomic_claims[0]
    assert atomic_round.has_conflict is False
    assert any(
        ev.nli_label is NLILabel.CONTRADICTION
        and ev.contradiction_withheld_reason == "ROUNDING_EQUIVALENT_VALUES"
        and ev.decisive is False
        for ev in atomic_round.evidence_items
    )

    # 2. Genuine same-metric, same-period conflict still triggers overlap resolution
    #    and preserves CONTRADICTED when merged span contradicts.
    claim_real = "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025."
    passage_real = RetrievedPassage(
        text=(
            "Datadog reported $1,050.1 million in fiscal 2025. "
            "Operating cash flow for Datadog was subsequently restated for fiscal 2025. "
            "In the audited restatement note for fiscal 2025, operating cash flow was $820.0 million."
        ),
        source_type="pdf",
        source_id="doc-d2-real",
        chunk_index=0,
        score=0.92,
        locator_type="page",
        locator={"page_number": 3},
    )

    def scorer_real(_c: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.04, 0.92, 0.04)
        if "$820.0 million" in item.text:
            return _scores(0.04, 0.89, 0.07)
        return _scores(0.90, 0.05, 0.05)

    svc_real = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService([passage_real]),  # type: ignore[arg-type]
        nli_provider=_FakeNLIProvider(scorer_real),
        enable_overlap_conflict_resolution=True,
    )
    resp_real = svc_real.verify_text(claim_real, policy=experimental_m16_aggregation_policy())
    assert resp_real.overall_verdict is Verdict.CONTRADICTED
    atomic_real = resp_real.claims[0].atomic_claims[0]
    assert len(atomic_real.overlap_resolutions) == 1
    assert atomic_real.overlap_resolutions[0].merged_nli_label is NLILabel.CONTRADICTION


# ---------------------------------------------------------------------------
# E2-D2.2.1: Narrow "paid $X in dividends" -> "dividends paid" extraction fix
# ---------------------------------------------------------------------------

_RW_TXN_04_P28_S0 = (
    "Dividends paid in 2025 were $5.00 billion compared with $4.80 billion in 2024, "
    "reflecting an increased dividend rate."
)
_RW_TXN_04_P28_TEXT = (
    f"{_RW_TXN_04_P28_S0} "
    "We used $1.48 billion to repurchase 8.5 million shares of our common stock "
    "compared with $929 million used in 2024 to repurchase 4.7 million shares."
)


def test_e2d221_extraction_paid_in_dividends() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    entries, qs = _extract_metric_values(
        "During 2025, Texas Instruments paid $4,999 million in dividends."
    )
    assert [(e.metric, e.quantity.value, sorted(e.years)) for e in entries] == [
        ("dividends paid", 4_999_000_000.0, [2025]),
    ]
    assert [(q.value, q.kind, sorted(y)) for q, y in qs] == [
        (4_999_000_000.0, "$", [2025]),
    ]


def test_e2d221_extraction_received_in_dividends_preserved() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    entries, qs = _extract_metric_values(
        "During 2025, Texas Instruments received $4,999 million in dividends."
    )
    assert [(e.metric, e.quantity.value, sorted(e.years)) for e in entries] == [
        ("dividends", 4_999_000_000.0, [2025]),
    ]
    assert [(q.value, q.kind, sorted(y)) for q, y in qs] == [
        (4_999_000_000.0, "$", [2025]),
    ]


def test_e2d221_extraction_revenue_not_dividends_paid() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    entries, qs = _extract_metric_values(
        "During 2025, Texas Instruments reported $4,999 million in revenue."
    )
    metrics = [(e.metric, e.quantity.value, sorted(e.years)) for e in entries]
    assert ("revenue", 4_999_000_000.0, [2025]) in metrics
    assert all(e.metric != "dividends paid" for e in entries)
    assert all(e.metric != "dividends" for e in entries)
    assert [(q.value, q.kind, sorted(y)) for q, y in qs] == [
        (4_999_000_000.0, "$", [2025]),
    ]


def test_e2d221_extraction_case_insensitive_paid() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    entries, qs = _extract_metric_values("The company PAID $4,999 million in dividends.")
    assert [(e.metric, e.quantity.value, sorted(e.years)) for e in entries] == [
        ("dividends paid", 4_999_000_000.0, []),
    ]
    assert [(q.value, q.kind, sorted(y)) for q, y in qs] == [
        (4_999_000_000.0, "$", []),
    ]


def test_e2d221_guard_rw_txn_04_p28_partial_evidence_and_unscoped() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    claim = (
        "During 2025, Texas Instruments paid $4,999 million in dividends "
        "and spent $1,477 million on stock repurchases."
    )
    res = contradiction_guard(claim, _RW_TXN_04_P28_TEXT)
    assert res.trusted is False
    assert res.reason_code == "PARTIAL_EVIDENCE_NO_CONFLICT"

    _, prem_qs = _extract_metric_values(_RW_TXN_04_P28_TEXT)
    by_val = {q.value: sorted(y) for q, y in prem_qs}
    assert by_val[5_000_000_000.0] == [2025]
    assert by_val[4_800_000_000.0] == [2024]
    assert by_val[1_480_000_000.0] == []
    assert by_val[929_000_000.0] == [2024]


def test_e2d221_guard_single_clause_rounding_equivalent() -> None:
    claim = "During 2025, Texas Instruments paid $4,999 million in dividends."
    res = contradiction_guard(claim, _RW_TXN_04_P28_S0)
    assert res.trusted is False
    assert res.reason_code == "ROUNDING_EQUIVALENT_VALUES"


def test_e2d221_guard_genuine_dividend_contradiction_trusted() -> None:
    claim = "During 2025, Texas Instruments paid $6,000 million in dividends."
    res = contradiction_guard(claim, _RW_TXN_04_P28_S0)
    assert res.trusted is True
    assert res.reason_code is None


def test_e2d221_guard_negative_revenue_alignment_and_strict_entailment() -> None:
    claim_rev = "During 2025, Texas Instruments reported $4,999 million in revenue."
    res_rev = contradiction_guard(claim_rev, _RW_TXN_04_P28_S0)
    assert res_rev.trusted is False
    assert res_rev.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    # Non-matching revenue value must remain UNRELATED_METRIC_NO_ALIGNMENT.
    res_rev_diff = contradiction_guard(
        "During 2025, Texas Instruments reported $6,000 million in revenue.",
        _RW_TXN_04_P28_S0,
    )
    assert res_rev_diff.trusted is False
    assert res_rev_diff.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    # Strict entailment guard remains unchanged.
    eg = entailment_guard(
        "During 2025, Texas Instruments paid $4,999 million in dividends.",
        _RW_TXN_04_P28_S0,
    )
    assert eg.trusted is False
    assert eg.reason_code == "NUMERIC_QUANTITY_NOT_IN_EVIDENCE"


# ---------------------------------------------------------------------------
# E2-D2.2.3: Coverage-gated metric alignment before value-only matching
# ---------------------------------------------------------------------------


def test_e2d223_exact_numeric_collision_between_unrelated_metrics() -> None:
    res = contradiction_guard(
        "In 2025, revenue was $500 million.",
        "In 2025, operating cash flow was $500 million.",
    )
    assert res.trusted is False
    assert res.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d223_rounded_numeric_collision_between_unrelated_metrics() -> None:
    # Revenue ($4,999M) vs dividends paid ($5.00B) on exact RW-TXN-04 p28 s0.
    res_rev = contradiction_guard(
        "During 2025, Texas Instruments reported $4,999 million in revenue.",
        _RW_TXN_04_P28_S0,
    )
    assert res_rev.trusted is False
    assert res_rev.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    # Dividends received ($4,999M) vs dividends paid ($5.00B): must not equate labels.
    res_recv = contradiction_guard(
        "During 2025, Texas Instruments received $4,999 million in dividends.",
        _RW_TXN_04_P28_S0,
    )
    assert res_recv.trusted is False
    assert res_recv.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d223_multiple_distinct_metrics_partial_numeric_match() -> None:
    res = contradiction_guard(
        "In 2025, revenue was $500 million and net income was $100 million.",
        "In 2025, operating cash flow was $500 million.",
    )
    assert res.trusted is False
    assert res.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"


def test_e2d223_repeated_identical_numbers_distinct_occurrence_ids() -> None:
    from app.services.claim_reasoning import _extract_metric_values

    # Two identical $500M occurrences in one clause map to distinct Quantity objects.
    entries_two, qs_two = _extract_metric_values(
        "In 2025, revenue was $500 million and net income was $500 million."
    )
    assert len(qs_two) == 2
    assert qs_two[0][0] is not qs_two[1][0]
    assert len(entries_two) == 2
    assert {id(e.quantity) for e in entries_two} == {id(q) for q, _ in qs_two}

    res_covered = contradiction_guard(
        "In 2025, revenue was $500 million and net income was $500 million.",
        "In 2025, operating cash flow was $500 million.",
    )
    assert res_covered.trusted is False
    assert res_covered.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"

    # One covered $500M and one UNEXTRACTED $500M: first entry MUST NOT cover the second.
    entries_one, qs_one = _extract_metric_values(
        "In 2025, revenue was $500 million and spent $500 million on acquisitions."
    )
    assert len(qs_one) == 2
    assert len(entries_one) == 1
    assert id(qs_one[0][0]) in {id(e.quantity) for e in entries_one}
    assert id(qs_one[1][0]) not in {id(e.quantity) for e in entries_one}

    res_uncovered = contradiction_guard(
        "In 2025, revenue was $500 million and spent $500 million on acquisitions.",
        "In 2025, operating cash flow was $500 million.",
    )
    assert res_uncovered.trusted is True
    assert res_uncovered.reason_code is None


def test_e2d223_unextracted_monetary_quantities_block_abstention() -> None:
    # Claim and premise both carry unextracted acquisition values alongside
    # unrelated extracted metrics ($500M revenue vs $500M dividends paid).
    res = contradiction_guard(
        "In 2025, Acme generated $500 million in revenue and spent $2,000 million on acquisitions.",
        "In 2025, Acme paid $500 million in dividends and spent $1,000 million on acquisitions.",
    )
    assert res.trusted is True
    assert res.reason_code is None


def test_e2d223_same_metric_and_period_scoping_controls() -> None:
    # Genuine same-metric contradiction remains trusted.
    assert (
        contradiction_guard(
            "During 2025, Texas Instruments paid $6,000 million in dividends.",
            _RW_TXN_04_P28_S0,
        ).trusted
        is True
    )
    # Same-metric rounded equivalent remains ROUNDING_EQUIVALENT_VALUES.
    r_round = contradiction_guard(
        "During 2025, Texas Instruments paid $4,999 million in dividends.",
        _RW_TXN_04_P28_S0,
    )
    assert r_round.trusted is False
    assert r_round.reason_code == "ROUNDING_EQUIVALENT_VALUES"
    # Period mismatch protection unchanged.
    r_period = contradiction_guard(
        "In 2025, revenue was $500 million.",
        "In 2024, operating cash flow was $500 million.",
    )
    assert r_period.trusted is False
    assert r_period.reason_code == "REPORTING_PERIOD_MISMATCH"
    # Strict entailment unchanged.
    eg = entailment_guard(
        "During 2025, Texas Instruments reported $4,999 million in revenue.",
        _RW_TXN_04_P28_S0,
    )
    assert eg.trusted is False
    assert eg.reason_code == "NUMERIC_QUANTITY_NOT_IN_EVIDENCE"
    # Pipe-table occurrence identity: shared Quantity objects cover both rows.
    table_res = contradiction_guard(
        "In FY2025, revenue was $500.",
        "Col1: Operating income | FY2025: $ 500",
    )
    assert table_res.trusted is False
    assert table_res.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"
    # Pipe-table with an uncovered same-period numeric cell must NOT suppress.
    table_uncovered = contradiction_guard(
        "In FY2025, revenue was $500.",
        "Col1: Operating income | FY2025: $ 500\nCol1: | FY2025: $ 999",
    )
    assert table_uncovered.trusted is True


# ---------------------------------------------------------------------------
# E2-D2.2.4: Legacy ungated unrelated-metric block removal regressions
# ---------------------------------------------------------------------------


def _e2d224_coverage_state(
    claim: str,
    evidence: str,
) -> tuple[bool, bool, bool, bool]:
    """Return ``(has_disjoint_metrics, claim_covered, premise_covered, has_match)``."""
    from app.services.claim_reasoning import (
        _canonicalize_metric_label,
        _extract_metric_values,
        _extract_non_expiration_years,
        _is_valid_metric_label,
        _normalize_spans,
        _period_compatible,
        _term_expiration_spans,
        _values_match,
        _values_rounding_equivalent,
    )

    claim_exp = _normalize_spans(_term_expiration_spans(claim))
    claim_years = _extract_non_expiration_years(claim, claim_exp)
    claim_entries, claim_scoped_qs = _extract_metric_values(claim)
    scoped_years = frozenset().union(
        *(ce.years for ce in claim_entries if ce.years),
        *(years for _, years in claim_scoped_qs if years),
    )
    effective_claim_years = scoped_years or claim_years

    premise_entries, premise_scoped_qs = _extract_metric_values(evidence)
    period_premise_entries = [
        pe for pe in premise_entries if _period_compatible(pe.years, effective_claim_years)
    ]
    period_premise_qs = [
        q for q, years in premise_scoped_qs if _period_compatible(years, effective_claim_years)
    ]

    claim_metrics = {
        m
        for m in (_canonicalize_metric_label(ce.metric) for ce in claim_entries)
        if _is_valid_metric_label(m)
    }
    premise_metrics = {
        m
        for m in (_canonicalize_metric_label(pe.metric) for pe in period_premise_entries)
        if _is_valid_metric_label(m)
    }
    has_disjoint_metrics = bool(
        claim_metrics and premise_metrics and claim_metrics.isdisjoint(premise_metrics)
    )

    covered_claim_ids = {
        id(ce.quantity)
        for ce in claim_entries
        if _is_valid_metric_label(_canonicalize_metric_label(ce.metric))
    }
    covered_premise_ids = {
        id(pe.quantity)
        for pe in period_premise_entries
        if _is_valid_metric_label(_canonicalize_metric_label(pe.metric))
    }
    claim_covered = all(id(q) in covered_claim_ids for q, _ in claim_scoped_qs)
    premise_covered = all(id(q) in covered_premise_ids for q in period_premise_qs)

    has_match = any(
        _values_match(cq, pq) or _values_rounding_equivalent(cq, pq)
        for cq, _ in claim_scoped_qs
        for pq in period_premise_qs
    )
    return has_disjoint_metrics, claim_covered, premise_covered, has_match


def _assert_e2d224_incomplete_coverage_preserved(claim: str, evidence: str) -> None:
    has_disjoint, claim_covered, premise_covered, has_match = _e2d224_coverage_state(
        claim, evidence
    )
    # Preconditions: disjoint extracted metrics with zero value matches (where the
    # removed legacy `# 3b` block would have fired), and incomplete occurrence coverage.
    assert has_disjoint is True
    assert has_match is False
    assert (claim_covered and premise_covered) is False

    res = contradiction_guard(claim, evidence)
    assert res.trusted is True
    assert res.reason_code is None


def test_e2d224_unextracted_acquisition_expenditure() -> None:
    claim = (
        "In 2025, Acme generated $500 million in revenue "
        "and spent $2,000 million on acquisitions."
    )
    evidence = (
        "In 2025, Acme paid $600 million in dividends "
        "and spent $1,000 million on acquisitions."
    )
    _assert_e2d224_incomplete_coverage_preserved(claim, evidence)


def test_e2d224_unextracted_capital_expenditure() -> None:
    claim = (
        "In 2025, Acme generated $500 million in revenue "
        "and spent $300 million on capital expenditures."
    )
    evidence = (
        "In 2025, Acme paid $600 million in dividends "
        "and spent $150 million on capital expenditures."
    )
    _assert_e2d224_incomplete_coverage_preserved(claim, evidence)


def test_e2d224_headerless_pipe_table_conflicting_row() -> None:
    claim = "In FY2025, revenue was $500."
    evidence = (
        "Col1: Operating income | FY2025: $ 600\n"
        "Col1: | FY2025: $ 150"
    )
    _assert_e2d224_incomplete_coverage_preserved(claim, evidence)


def test_e2d224_unextracted_share_repurchase_amount_and_count() -> None:
    claim = (
        "In 2025, revenue was $500 million "
        "and we used $2.00 billion to repurchase 10.0 million shares."
    )
    evidence = (
        "In 2025, dividends paid were $600 million "
        "and we used $1.48 billion to repurchase 8.5 million shares."
    )
    _assert_e2d224_incomplete_coverage_preserved(claim, evidence)


def test_e2d224_unextracted_share_repurchase_count_both_sides() -> None:
    claim = (
        "In 2025, revenue was $500 million "
        "and we repurchased 10.0 million shares."
    )
    evidence = (
        "In 2025, dividends paid were $600 million "
        "and we repurchased 8.5 million shares."
    )
    _assert_e2d224_incomplete_coverage_preserved(claim, evidence)


def test_e2d224_positive_control_fully_covered_disjoint_metrics() -> None:
    claim = "In 2025, revenue was $500 million."
    evidence = "In 2025, operating cash flow was $600 million."

    has_disjoint, claim_covered, premise_covered, has_match = _e2d224_coverage_state(
        claim, evidence
    )
    assert has_disjoint is True
    assert claim_covered is True
    assert premise_covered is True
    assert has_match is False

    res = contradiction_guard(claim, evidence)
    assert res.trusted is False
    assert res.reason_code == "UNRELATED_METRIC_NO_ALIGNMENT"







