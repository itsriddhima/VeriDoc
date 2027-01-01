"""Focused tests for E1-B same-chunk overlap-group conflict resolution."""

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
from app.services.evidence_windowing import (
    EvidenceWindow,
    WINDOW_2_MERGED_OVERLAP_STRATEGY,
    WINDOW_2_STRATEGY,
    build_merged_overlap_window,
)
from app.services.nli_provider import CrossEncoderNLIProvider, NLIInputError
from app.services.vector_store import RetrievedPassage
from app.services.verdict_aggregation import (
    ConflictScope,
    ReasonCode,
    experimental_m16_aggregation_policy,
)
from app.services.verification_pipeline import VerificationPipelineService


def _passage(
    text: str,
    *,
    source_type: str = "pdf",
    source_id: str = "doc-ddog",
    chunk_index: int = 0,
    score: float = 0.92,
    locator_type: str = "pdf_page",
    locator: dict[str, Any] | None = None,
) -> RetrievedPassage:
    return RetrievedPassage(
        text=text,
        source_type=source_type,
        source_id=source_id,
        chunk_index=chunk_index,
        score=score,
        locator_type=locator_type,
        locator=locator if locator is not None else {"page_number": 42},
    )


def _scores(e: float, c: float, n: float) -> NLIScores:
    return NLIScores(entailment=e, contradiction=c, neutral=n)


class FakeRetrievalService:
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


class FakeNLIProvider:
    model_id = "cross-encoder/nli-deberta-v3-base"
    model_revision = "rev-test"

    def __init__(self, scorer: Any) -> None:
        self._scorer = scorer
        self.evaluated_texts: list[str] = []

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        results: list[NLIResult] = []
        for item in evidence:
            self.evaluated_texts.append(item.text)
            scores = self._scorer(claim_text, item)
            label = max(
                (
                    (NLILabel.ENTAILMENT, scores.entailment),
                    (NLILabel.CONTRADICTION, scores.contradiction),
                    (NLILabel.NEUTRAL, scores.neutral),
                ),
                key=lambda pair: pair[1],
            )[0]
            results.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    predicted_label=label,
                    scores=scores,
                )
            )
        return tuple(results)


def _make_service(
    passages: list[RetrievedPassage],
    scorer: Any,
    *,
    window_builder: Any | None = None,
    enable_overlap_conflict_resolution: bool = True,
) -> tuple[VerificationPipelineService, FakeNLIProvider]:
    nli = FakeNLIProvider(scorer)
    kwargs: dict[str, Any] = {
        "retrieval_service": FakeRetrievalService(passages),
        "nli_provider": nli,
        "enable_overlap_conflict_resolution": enable_overlap_conflict_resolution,
    }
    if window_builder is not None:
        kwargs["window_builder"] = window_builder
    return VerificationPipelineService(**kwargs), nli


def test_rw_ddog_01_resolves_within_overlap_group_conflict_preserving_provenance(
    monkeypatch: Any,
) -> None:
    # Isolate E1-B overlap-merging mechanics and provenance preservation on the
    # original RW-DDOG-01 split-window prose (whose prior-year sentence is now
    # withheld by the real E2-D2 guard; see
    # test_e2d2_rw_ddog_01_prior_year_contradiction_withheld_before_overlap_resolution).
    from app.services import verification_pipeline as vp
    from app.services.claim_reasoning import ContradictionGuardResult

    monkeypatch.setattr(
        vp,
        "contradiction_guard",
        lambda _claim, _premise: ContradictionGuardResult(True),
    )

    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In the prior year ended December 31, 2024, operating cash flow was $870.5 million.",
        source_id="47c8600d-2be8-5db3-84db-6fde56249a35",
        chunk_index=3,
        locator={"page_number": 58, "section": "Liquidity"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            # Merged span (0, 1, 2) has full context without duplicating sentence 1.
            assert item.text.count("strong collections") == 1
            return _scores(0.93, 0.03, 0.04)
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            return _scores(0.86, 0.07, 0.07)
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.10, 0.10, 0.80)

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.SUPPORTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.SUPPORTED
    assert atomic.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert atomic.has_conflict is False
    assert atomic.conflicts == []
    assert len(atomic.evidence_items) == 1

    ev = atomic.evidence_items[0]
    assert ev.source_type == "pdf"
    assert ev.source_id == "47c8600d-2be8-5db3-84db-6fde56249a35"
    assert ev.chunk_index == 3
    assert ev.sentence_indices == [0, 1, 2]
    assert ev.locator_type == "pdf_page"
    assert ev.locator is not None
    assert ev.locator["page_number"] == 58
    assert ev.locator["section"] == "Liquidity"
    assert ev.locator["strategy"] == WINDOW_2_MERGED_OVERLAP_STRATEGY
    assert len(ev.merged_from_window_ids) == 2

    assert len(atomic.overlap_resolutions) == 1
    diag = atomic.overlap_resolutions[0]
    assert diag.status == "resolved_entailment"
    assert diag.merged_window_id == ev.window_id
    assert diag.merged_sentence_indices == [0, 1, 2]
    assert set(diag.original_window_ids) == set(ev.merged_from_window_ids)
    assert len(diag.entailment_window_ids) == 1
    assert len(diag.contradiction_window_ids) == 1


def test_rw_txn_05_remains_contradicted() -> None:
    passage = _passage(
        "As of December 31, 2025, Texas Instruments had no borrowings drawn on its revolving credit facility. "
        "The company also had no commercial paper outstanding as of December 31, 2025. "
        "Total debt consisted solely of senior notes.",
        source_id="c727eb91-525e-5894-857c-81a4671eb089",
        chunk_index=1,
    )
    claim = (
        "As of December 31, 2025, Texas Instruments had borrowings drawn on its "
        "revolving credit facility and commercial paper outstanding."
    )

    svc, _ = _make_service([passage], lambda _c, _i: _scores(0.03, 0.94, 0.03))
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.CONTRADICTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.CONTRADICTED
    assert atomic.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE
    assert atomic.overlap_resolutions == []


def test_genuine_same_chunk_contradiction_preserved_when_merged_contradicts() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow for Datadog was subsequently restated for fiscal 2025. "
        "In the audited restatement note for fiscal 2025, operating cash flow was $820.0 million.",
        chunk_index=2,
    )
    claim = "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.04, 0.91, 0.05)
        if "$820.0 million" in item.text:
            return _scores(0.05, 0.89, 0.06)
        return _scores(0.88, 0.06, 0.06)

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.CONTRADICTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.CONTRADICTED
    assert atomic.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "resolved_contradiction"


def test_uncertain_merged_resolution_abstains_and_preserves_original_conflict() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow for Datadog reflected timing effects during fiscal 2025. "
        "Operating cash flow was $914.7 million in fiscal 2025.",
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.20, 0.15, 0.65)
        if "$914.7 million" in item.text:
            return _scores(0.05, 0.85, 0.10)
        return _scores(0.88, 0.05, 0.07)

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert atomic.has_conflict is True
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_uncertain"
    assert len(atomic.evidence_items) == 2


def test_incomplete_or_untrusted_merged_entailment_never_becomes_supported() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow generated by Datadog reflected working capital changes in fiscal 2025. "
        "Datadog did not report operating cash flow of $914.7 million in fiscal 2025.",
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            # Even if NLI erroneously emits high entailment, negation mismatch
            # in entailment_guard must block it from becoming SUPPORTED.
            return _scores(0.92, 0.04, 0.04)
        if "did not report" in item.text:
            return _scores(0.04, 0.90, 0.06)
        return _scores(0.88, 0.06, 0.06)

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_untrusted_entailment"


def test_token_overflow_on_merged_span_never_truncates_and_abstains() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow reflected $135.4 million of capex in fiscal 2025. "
        "In fiscal 2025, operating cash flow was $914.7 million.",
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise NLIInputError(
                "NLI input pair at index 0 has 612 tokens, exceeding maximum allowed length 512. "
                "Truncation is not permitted."
            )
        if "$914.7 million" in item.text:
            return _scores(0.05, 0.85, 0.10)
        return _scores(0.88, 0.05, 0.07)

    svc, nli = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_token_limit"
    # Verify original conflicting windows are preserved (not truncated or dropped).
    assert len(atomic.evidence_items) == 2
    assert len(nli.evaluated_texts) == 3


def test_missing_provenance_abstains_cleanly() -> None:
    passage = _passage(
        "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025. "
        "Operating cash flow was $914.7 million in fiscal 2025.",
    )
    claim = "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025."

    def bad_window_builder(parent: EvidenceItem) -> tuple[EvidenceWindow, ...]:
        # Emit overlapping windows with out-of-bounds sentence_indices (index 99).
        w1 = EvidenceWindow(
            window_id="win1_bad_a",
            parent_evidence_id=parent.evidence_id,
            source_type=parent.source_type,
            source_id=parent.source_id,
            chunk_index=parent.chunk_index,
            sentence_indices=(0, 1),
            text="Datadog reported operating cash flow of $1,050.1 million in fiscal 2025.",
            strategy=WINDOW_2_STRATEGY,
            is_overlapping=True,
            retrieval_score=parent.retrieval_score,
            locator_type=parent.locator_type,
            locator=parent.locator,
        )
        w2 = EvidenceWindow(
            window_id="win1_bad_b",
            parent_evidence_id=parent.evidence_id,
            source_type=parent.source_type,
            source_id=parent.source_id,
            chunk_index=parent.chunk_index,
            sentence_indices=(1, 99),
            text="Operating cash flow was $914.7 million in fiscal 2025.",
            strategy=WINDOW_2_STRATEGY,
            is_overlapping=True,
            retrieval_score=parent.retrieval_score,
            locator_type=parent.locator_type,
            locator=parent.locator,
        )
        return (w1, w2)

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        if "914.7" in item.text:
            return _scores(0.05, 0.87, 0.08)
        return _scores(0.89, 0.05, 0.06)

    svc, _ = _make_service([passage], scorer, window_builder=bad_window_builder)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_missing_provenance"


def test_build_merged_overlap_window_rejects_inconsistent_parent() -> None:
    p1 = EvidenceItem.from_retrieved_passage(_passage("Sentence one. Sentence two."))
    p2 = EvidenceItem.from_retrieved_passage(_passage("Sentence three. Sentence four.", chunk_index=1))
    w1 = EvidenceWindow(
        window_id="win1_a",
        parent_evidence_id=p1.evidence_id,
        source_type=p1.source_type,
        source_id=p1.source_id,
        chunk_index=0,
        sentence_indices=(0, 1),
        text="Sentence one. Sentence two.",
        strategy=WINDOW_2_STRATEGY,
        is_overlapping=True,
        retrieval_score=0.9,
        locator_type=p1.locator_type,
        locator=p1.locator,
    )
    w2 = EvidenceWindow(
        window_id="win1_b",
        parent_evidence_id=p2.evidence_id,
        source_type=p2.source_type,
        source_id=p2.source_id,
        chunk_index=1,
        sentence_indices=(1, 2),
        text="Sentence two. Sentence three.",
        strategy=WINDOW_2_STRATEGY,
        is_overlapping=True,
        retrieval_score=0.9,
        locator_type=p2.locator_type,
        locator=p2.locator,
    )
    try:
        build_merged_overlap_window(
            parent_evidence=p1,
            group_windows=[w1, w2],
            sentence_indices=(0, 1, 2),
        )
        assert False, "Expected ValueError for inconsistent parent/chunk provenance."
    except ValueError:
        pass


def test_non_overlapping_cross_chunk_and_cross_source_conflicts_untouched() -> None:
    # Cross-chunk conflict within same source: chunk 0 entails, chunk 1 contradicts.
    chunk0 = _passage(
        "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025.",
        source_id="doc-1",
        chunk_index=0,
    )
    chunk1 = _passage(
        "Datadog generated $900.0 million in operating cash flow in fiscal 2025.",
        source_id="doc-1",
        chunk_index=1,
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        if "$900.0" in item.text:
            return _scores(0.05, 0.90, 0.05)
        return _scores(0.90, 0.05, 0.05)

    svc, nli = _make_service([chunk0, chunk1], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert atomic.conflicts[0].scope is ConflictScope.WITHIN_SOURCE
    assert atomic.overlap_resolutions == []
    assert len(nli.evaluated_texts) == 2

    # Cross-source conflict: doc-1 entails, doc-2 contradicts.
    doc2 = _passage(
        "Datadog generated $900.0 million in operating cash flow in fiscal 2025.",
        source_id="doc-2",
        chunk_index=0,
    )
    svc_cross, nli_cross = _make_service([chunk0, doc2], scorer)
    res_cross = svc_cross.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res_cross.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic_cross = res_cross.claims[0].atomic_claims[0]
    assert atomic_cross.conflicts[0].scope is ConflictScope.CROSS_SOURCE
    assert atomic_cross.overlap_resolutions == []
    assert len(nli_cross.evaluated_texts) == 2


def test_issuer_context_is_configurable_and_disabled_by_default() -> None:
    default_provider = CrossEncoderNLIProvider()
    assert default_provider.enable_issuer_context is False

    enabled_provider = CrossEncoderNLIProvider(enable_issuer_context=True)
    assert enabled_provider.enable_issuer_context is True


# ---------------------------------------------------------------------------
# E1-B.1 Hardening & Adversarial Tests
# ---------------------------------------------------------------------------


def _make_win(
    parent: EvidenceItem,
    *,
    window_id: str,
    sentence_indices: tuple[int, ...],
    text: str,
    strategy: str = WINDOW_2_STRATEGY,
    locator_type: str | None = None,
    locator: dict[str, Any] | None = None,
    use_parent_locator: bool = True,
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=window_id,
        parent_evidence_id=parent.evidence_id,
        source_type=parent.source_type,
        source_id=parent.source_id,
        chunk_index=parent.chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        strategy=strategy,
        is_overlapping=True,
        retrieval_score=parent.retrieval_score,
        locator_type=parent.locator_type if locator_type is None else locator_type,
        locator=(
            dict(parent.locator) if parent.locator is not None else None
        )
        if use_parent_locator
        else locator,
    )


def test_build_merged_rejects_focused_window_with_removed_or_stripped_text() -> None:
    import pytest

    from app.services.claim_relevance import FOCUSED_WINDOW_STRATEGY

    parent = EvidenceItem.from_retrieved_passage(
        _passage(
            "Sentence zero. Sentence one. Sentence two.",
            locator={"page_number": 10},
        )
    )
    # Simulate _focus_window dropping sentence zero while keeping indices (0, 1)
    # (the exact_mapping=False hazard).
    w_focused_drop = _make_win(
        parent,
        window_id="win1_focused_drop",
        sentence_indices=(0, 1),
        text="Sentence one.",
        strategy=FOCUSED_WINDOW_STRATEGY,
    )
    w_full = _make_win(
        parent,
        window_id="win1_full",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
    )
    with pytest.raises(ValueError, match="does not exactly match"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w_focused_drop, w_full],
            sentence_indices=(0, 1, 2),
        )

    # Simulate page-furniture stripping changing window text relative to parent.
    parent_furniture = EvidenceItem.from_retrieved_passage(
        _passage(
            "Datadog reported $1,050.1 million in 2025. Page 10. Operating cash flow was strong.",
            locator={"page_number": 10},
        )
    )
    w_stripped = _make_win(
        parent_furniture,
        window_id="win1_stripped",
        sentence_indices=(0, 1),
        text="Datadog reported $1,050.1 million in 2025.",
        strategy=FOCUSED_WINDOW_STRATEGY,
    )
    w_tail = _make_win(
        parent_furniture,
        window_id="win1_tail",
        sentence_indices=(1, 2),
        text="Page 10. Operating cash flow was strong.",
    )
    with pytest.raises(ValueError, match="does not exactly match"):
        build_merged_overlap_window(
            parent_evidence=parent_furniture,
            group_windows=[w_stripped, w_tail],
            sentence_indices=(0, 1, 2),
        )


def test_build_merged_rejects_non_contiguous_indices_and_invalid_provenance() -> None:
    import pytest

    parent = EvidenceItem.from_retrieved_passage(
        _passage(
            "Sentence zero. Sentence one. Sentence two.",
            locator={"page_number": 12},
        )
    )
    w01 = _make_win(
        parent,
        window_id="w01",
        sentence_indices=(0, 1),
        text="Sentence zero. Sentence one.",
    )
    w12 = _make_win(
        parent,
        window_id="w12",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
    )

    # 1. Non-contiguous requested merged indices (0, 2) omitting sentence 1.
    with pytest.raises(ValueError, match="contiguous"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w01, w12],
            sentence_indices=(0, 2),
        )

    # 2. Non-contiguous input window indices.
    w02 = _make_win(
        parent,
        window_id="w02",
        sentence_indices=(0, 2),
        text="Sentence zero. Sentence two.",
    )
    with pytest.raises(ValueError, match="non-contiguous"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w02, w12],
            sentence_indices=(0, 1, 2),
        )

    # 3. Page number mismatch: populated (12) vs None.
    w12_none_page = _make_win(
        parent,
        window_id="w12_none",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
        use_parent_locator=False,
        locator={"page_number": None},
    )
    with pytest.raises(ValueError, match="page_number"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w01, w12_none_page],
            sentence_indices=(0, 1, 2),
        )

    # 4. Page number mismatch: missing key vs populated (12).
    w12_missing_page = _make_win(
        parent,
        window_id="w12_missing",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
        use_parent_locator=False,
        locator={},
    )
    with pytest.raises(ValueError, match="page_number"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w01, w12_missing_page],
            sentence_indices=(0, 1, 2),
        )

    # 5. Page number mismatch: None on parent vs populated (12) on window.
    parent_no_page = EvidenceItem.from_retrieved_passage(
        _passage(
            "Sentence zero. Sentence one. Sentence two.",
            locator={},
        )
    )
    w01_np = _make_win(
        parent_no_page,
        window_id="w01_np",
        sentence_indices=(0, 1),
        text="Sentence zero. Sentence one.",
    )
    w12_with_page = _make_win(
        parent_no_page,
        window_id="w12_wp",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
        use_parent_locator=False,
        locator={"page_number": 12},
    )
    with pytest.raises(ValueError, match="page_number"):
        build_merged_overlap_window(
            parent_evidence=parent_no_page,
            group_windows=[w01_np, w12_with_page],
            sentence_indices=(0, 1, 2),
        )

    # 6. Locator type mismatch.
    w12_bad_loc_type = _make_win(
        parent,
        window_id="w12_loc",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
        locator_type="sec_section",
    )
    with pytest.raises(ValueError, match="locator_type"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w01, w12_bad_loc_type],
            sentence_indices=(0, 1, 2),
        )

    # 7. Coverage mismatch: group windows only cover (0, 1) while (0, 1, 2) requested.
    w01_dup = _make_win(
        parent,
        window_id="w01_dup",
        sentence_indices=(0, 1),
        text="Sentence zero. Sentence one.",
    )
    with pytest.raises(ValueError, match="do not exactly cover"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w01, w01_dup],
            sentence_indices=(0, 1, 2),
        )


def test_build_merged_rejects_duplicate_window_id() -> None:
    import pytest

    parent = EvidenceItem.from_retrieved_passage(
        _passage("Sentence zero. Sentence one. Sentence two.")
    )
    w1 = _make_win(
        parent,
        window_id="same_id",
        sentence_indices=(0, 1),
        text="Sentence zero. Sentence one.",
    )
    w2 = _make_win(
        parent,
        window_id="same_id",
        sentence_indices=(1, 2),
        text="Sentence one. Sentence two.",
    )
    with pytest.raises(ValueError, match="Duplicate window_id"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[w1, w2],
            sentence_indices=(0, 1, 2),
        )


def test_non_blocking_disagreement_does_not_trigger_e1b_or_alter_verdict() -> None:
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        chunk_index=3,
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )
    policy = experimental_m16_aggregation_policy()
    assert policy.min_conflict_probability is not None

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise AssertionError("E1-B must not run on non-blocking disagreement.")
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            # Decisive entailment (>= 0.80)
            return _scores(0.92, 0.04, 0.04)
        # Non-decisive contradiction (0.45 < effective_contradiction_threshold)
        return _scores(0.20, 0.45, 0.35)

    svc, nli = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=policy)

    assert res.overall_verdict is Verdict.SUPPORTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.SUPPORTED
    assert atomic.has_conflict is False
    assert atomic.has_disagreement is True
    assert len(atomic.conflicts) == 1
    assert atomic.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP
    assert atomic.overlap_resolutions == []
    assert len(nli.evaluated_texts) == 2
    assert res.stage_latency_ms.overlap_resolution_nli_ms == 0.0


def test_multiple_independent_overlap_groups_do_not_contaminate() -> None:
    # Single chunk with two disjoint overlapping groups emitted via window_builder:
    #   Group A (0,1,2): resolves to decisive entailment.
    #   Group B (4,5,6): uncertain merged span -> abstains & preserves original conflict.
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million. "
        "Unrelated boilerplate note about office leases in Boston. "
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow timing for Datadog varied in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $914.7 million.",
        chunk_index=5,
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    from app.services.evidence_windowing import segment_sentences

    def two_group_window_builder(parent: EvidenceItem) -> tuple[EvidenceWindow, ...]:
        sents = segment_sentences(parent.text)
        return (
            _make_win(parent, window_id="ga_01", sentence_indices=(0, 1), text=f"{sents[0]} {sents[1]}"),
            _make_win(parent, window_id="ga_12", sentence_indices=(1, 2), text=f"{sents[1]} {sents[2]}"),
            _make_win(parent, window_id="gb_45", sentence_indices=(4, 5), text=f"{sents[4]} {sents[5]}"),
            _make_win(parent, window_id="gb_56", sentence_indices=(5, 6), text=f"{sents[5]} {sents[6]}"),
        )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            if "$870.5 million" in item.text:
                return _scores(0.93, 0.03, 0.04)  # Group A resolves to entailment
            if "$914.7 million" in item.text:
                return _scores(0.25, 0.20, 0.55)  # Group B abstains (uncertain)
            raise AssertionError(f"Unexpected merged text: {item.text!r}")
        if "$870.5 million" in item.text:
            return _scores(0.05, 0.88, 0.07)
        if "$914.7 million" in item.text:
            return _scores(0.05, 0.86, 0.09)
        return _scores(0.90, 0.05, 0.05)

    svc, _ = _make_service([passage], scorer, window_builder=two_group_window_builder)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 2

    statuses = [r.status for r in atomic.overlap_resolutions]
    assert "resolved_entailment" in statuses
    assert "abstained_uncertain" in statuses
    # Group A merged window is in evidence_items; Group B's original windows are preserved.
    merged_evs = [
        e for e in atomic.evidence_items if e.locator and e.locator.get("strategy") == WINDOW_2_MERGED_OVERLAP_STRATEGY
    ]
    assert len(merged_evs) == 1
    assert "$870.5 million" in merged_evs[0].text
    assert "$914.7 million" not in merged_evs[0].text
    preserved_b = [e for e in atomic.evidence_items if "$914.7 million" in e.text]
    assert len(preserved_b) == 1


def test_neutral_bridging_evidence_never_creates_decisive_verdict() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow reflected seasonal collections in fiscal 2025. "
        "Additional disclosures discuss Datadog operating cash flow trends. "
        "In fiscal 2025, operating cash flow was $870.5 million.",
        chunk_index=0,
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            # Neutral merged span must abstain, never SUPPORTED or CONTRADICTED.
            return _scores(0.10, 0.05, 0.85)
        if "$1,050.1 million" in item.text:
            return _scores(0.89, 0.05, 0.06)
        if "$870.5 million" in item.text:
            return _scores(0.04, 0.89, 0.07)
        return _scores(0.05, 0.05, 0.90)  # Neutral bridging window

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert atomic.has_conflict is True
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_uncertain"
    assert atomic.overlap_resolutions[0].merged_nli_label is NLILabel.NEUTRAL
    # All 3 original windows (including neutral bridging window) are preserved.
    assert len(atomic.evidence_items) == 3


def test_compound_claim_rollup_preserved_with_overlap_resolution() -> None:
    cash_passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        chunk_index=0,
    )
    debt_passage = _passage(
        "Datadog had zero debt outstanding in fiscal 2025.",
        chunk_index=1,
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million in operating cash flow, "
        "and Datadog had $500 million in debt outstanding in fiscal 2025."
    )

    def scorer(atomic_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if "operating cash flow" in atomic_claim:
            if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
                return _scores(0.93, 0.03, 0.04)
            if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
                return _scores(0.88, 0.06, 0.06)
            if "$870.5 million" in item.text:
                return _scores(0.05, 0.87, 0.08)
            return _scores(0.10, 0.10, 0.80)
        # Second atomic claim is contradicted.
        return _scores(0.04, 0.92, 0.04)

    svc, _ = _make_service([cash_passage, debt_passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    # Compound claim has 1 SUPPORTED (via E1-B) and 1 CONTRADICTED -> overall CONTRADICTED.
    assert len(res.claims[0].atomic_claims) == 2
    cash_atomic = next(
        a for a in res.claims[0].atomic_claims if "operating cash flow" in a.claim_text
    )
    assert len(cash_atomic.overlap_resolutions) == 1
    assert cash_atomic.overlap_resolutions[0].status == "resolved_entailment"
    verdicts = {a.verdict for a in res.claims[0].atomic_claims}
    assert Verdict.SUPPORTED in verdicts
    assert Verdict.CONTRADICTED in verdicts
    assert res.overall_verdict is Verdict.CONTRADICTED
    assert res.claims[0].overall_verdict is Verdict.CONTRADICTED


def test_failed_nli_reevaluation_abstains_and_preserves_original_conflict() -> None:
    from app.services.nli_provider import NLIProviderError

    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow for Datadog reflected strong collections in fiscal 2025. "
        "In fiscal 2025, operating cash flow was $870.5 million.",
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise NLIProviderError("Simulated backend inference timeout")
        if "$870.5 million" in item.text:
            return _scores(0.05, 0.87, 0.08)
        return _scores(0.90, 0.05, 0.05)

    svc, nli = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_nli_error"
    assert len(atomic.evidence_items) == 2
    assert len(nli.evaluated_texts) == 3


def test_telemetry_distinguishes_overlap_nli_ms_without_double_counting() -> None:
    import time

    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            time.sleep(0.025)
            return _scores(0.93, 0.03, 0.04)
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            return _scores(0.86, 0.07, 0.07)
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.10, 0.10, 0.80)

    svc, _ = _make_service([passage], scorer)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    lat = res.stage_latency_ms
    assert lat.overlap_resolution_nli_ms >= 15.0
    # aggregation_ms must NOT contain the slept overlap resolution NLI call.
    assert lat.aggregation_ms < lat.overlap_resolution_nli_ms
    stage_sum = (
        lat.extraction_ms
        + lat.retrieval_ms
        + lat.windowing_ms
        + lat.relevance_ms
        + lat.nli_ms
        + lat.overlap_resolution_nli_ms
        + lat.aggregation_ms
    )
    assert stage_sum <= lat.total_ms + 1.0


def test_duplicate_inconsistent_window_identity_in_pipeline_abstains() -> None:
    passage = _passage(
        "Datadog generated $1,050.1 million in fiscal 2025. "
        "Operating cash flow for Datadog reflected strong collections in fiscal 2025. "
        "In fiscal 2025, operating cash flow was $870.5 million.",
    )
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."
    parent = EvidenceItem.from_retrieved_passage(passage)

    w1 = _make_win(
        parent,
        window_id="win1_a",
        sentence_indices=(0, 1),
        text="Datadog generated $1,050.1 million in fiscal 2025. Operating cash flow for Datadog reflected strong collections in fiscal 2025.",
    )
    w2_a = _make_win(
        parent,
        window_id="win1_dup",
        sentence_indices=(1, 2),
        text="Operating cash flow for Datadog reflected strong collections in fiscal 2025. In fiscal 2025, operating cash flow was $870.5 million.",
    )
    w2_b = _make_win(
        parent,
        window_id="win1_dup",
        sentence_indices=(1, 2),
        text="Operating cash flow for Datadog reflected strong collections in fiscal 2025. In fiscal 2025, operating cash flow was $870.5 million.",
        use_parent_locator=False,
        locator={"page_number": 999},  # Inconsistent locator for same window_id!
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        if "$870.5 million" in item.text:
            return _scores(0.05, 0.87, 0.08)
        return _scores(0.89, 0.05, 0.06)

    svc, nli = _make_service(
        [passage],
        scorer,
        window_builder=lambda _p: (w1, w2_a, w2_b),
    )
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_missing_provenance"
    assert len(nli.evaluated_texts) == 2
    assert res.stage_latency_ms.overlap_resolution_nli_ms == 0.0


def test_real_focus_window_altered_text_rejected_from_reconstruction() -> None:
    import pytest

    from app.services.claim_relevance import _focus_window, build_claim_anchors

    passage = _passage(
        "Datadog generated $1,050.1 million in fiscal 2025. "
        "Confidential Page 12. "
        "Operating cash flow for Datadog was $870.5 million in fiscal 2024.",
        locator={"page_number": 12},
    )
    parent = EvidenceItem.from_retrieved_passage(passage)
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."
    weights = build_claim_anchors(claim).terms

    w01 = _make_win(
        parent,
        window_id="w01",
        sentence_indices=(0, 1),
        text="Datadog generated $1,050.1 million in fiscal 2025. Confidential Page 12.",
    )
    w12 = _make_win(
        parent,
        window_id="w12",
        sentence_indices=(1, 2),
        text="Confidential Page 12. Operating cash flow for Datadog was $870.5 million in fiscal 2024.",
    )
    # Call the real _focus_window on w01 with furniture stripped.
    focused_w01, dropped = _focus_window(
        w01,
        "Datadog generated $1,050.1 million in fiscal 2025.",
        weights,
        furniture_removed=True,
    )
    assert focused_w01 is not None
    assert dropped == ()
    assert focused_w01.sentence_indices == (0, 1)
    assert "Confidential Page 12" not in focused_w01.text

    # Reconstructing with the real _focus_window output must fail closed rather
    # than silently restoring the stripped text.
    with pytest.raises(ValueError, match="does not exactly match"):
        build_merged_overlap_window(
            parent_evidence=parent,
            group_windows=[focused_w01, w12],
            sentence_indices=(0, 1, 2),
        )


def test_real_focus_window_preserves_negation_qualification_cue() -> None:
    from app.services.claim_relevance import _focus_window, build_claim_anchors

    passage = _passage(
        "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025. "
        "Datadog did not include discontinued operations in fiscal 2025.",
        locator={"page_number": 15},
    )
    parent = EvidenceItem.from_retrieved_passage(passage)
    claim = "Datadog generated $1,050.1 million in operating cash flow in fiscal 2025."
    weights = build_claim_anchors(claim).terms

    w = _make_win(
        parent,
        window_id="w_neg",
        sentence_indices=(0, 1),
        text=parent.text,
    )
    focused, dropped = _focus_window(w, parent.text, weights, furniture_removed=False)
    # Negation cue prevents dropping the qualifying sentence even when its anchors
    # are a strict subset of sentence 0.
    assert focused is None
    assert dropped == ()


def test_failed_reconstruction_preserves_full_original_provenance_fields() -> None:
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        source_id="doc-prov",
        chunk_index=7,
        locator={"page_number": 58, "section": "Cash Flows"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )
    parent = EvidenceItem.from_retrieved_passage(passage)

    # Deliberately omit page_number on w1 (missing vs 58) so
    # reconstruction fails cleanly and must preserve every original field.
    w1 = _make_win(
        parent,
        window_id="w1_orig",
        sentence_indices=(0, 1),
        text="For the year ended December 31, 2025, Datadog generated $1,050.1 million. Operating cash flow for Datadog reflected strong collections in December 2025.",
        use_parent_locator=False,
        locator={"section": "Cash Flows"},
    )
    w2 = _make_win(
        parent,
        window_id="w2_orig",
        sentence_indices=(1, 2),
        text="Operating cash flow for Datadog reflected strong collections in December 2025. In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        if "$870.5 million" in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.91, 0.04, 0.05)

    svc, nli = _make_service(
        [passage],
        scorer,
        window_builder=lambda _p: (w1, w2),
    )
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is True
    assert atomic.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "abstained_missing_provenance"
    assert len(nli.evaluated_texts) == 2

    assert len(atomic.evidence_items) == 2
    by_id = {e.window_id: e for e in atomic.evidence_items}
    assert set(by_id) == {"w1_orig", "w2_orig"}
    assert by_id["w1_orig"].parent_evidence_id == parent.evidence_id
    assert by_id["w1_orig"].source_id == "doc-prov"
    assert by_id["w1_orig"].chunk_index == 7
    assert by_id["w1_orig"].sentence_indices == [0, 1]
    assert by_id["w1_orig"].text == w1.text
    assert by_id["w1_orig"].nli_label is NLILabel.ENTAILMENT
    assert by_id["w1_orig"].nli_scores.entailment == 0.91
    assert "page_number" not in by_id["w1_orig"].locator
    assert by_id["w1_orig"].locator["section"] == "Cash Flows"
    assert by_id["w2_orig"].parent_evidence_id == parent.evidence_id
    assert by_id["w2_orig"].sentence_indices == [1, 2]
    assert by_id["w2_orig"].text == w2.text
    assert by_id["w2_orig"].nli_label is NLILabel.CONTRADICTION
    assert by_id["w2_orig"].nli_scores.contradiction == 0.88
    assert by_id["w2_orig"].locator["page_number"] == 58


def test_per_group_blocking_semantics_skips_non_blocking_group_when_other_group_conflicts() -> None:
    # Claim has two overlap groups in the same chunk:
    #   Group A (0,1,2): decisive entail (0.92) vs decisive contra (0.89) -> blocking.
    #   Group B (4,5,6): decisive entail (0.91) vs non-decisive contra (0.45) -> non-blocking.
    # Under min_conflict_probability=0.6, outcome.has_conflict is True (from Group A),
    # so E1-B must resolve ONLY Group A and leave Group B untouched.
    from app.services.evidence_windowing import segment_sentences

    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million. "
        "Unrelated boilerplate sentence separating overlap groups. "
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog remained solid in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $914.7 million.",
        chunk_index=2,
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )
    policy = experimental_m16_aggregation_policy()
    assert policy.min_conflict_probability is not None

    def two_group_builder(parent: EvidenceItem) -> tuple[EvidenceWindow, ...]:
        s = segment_sentences(parent.text)
        return (
            _make_win(parent, window_id="ga_01", sentence_indices=(0, 1), text=f"{s[0]} {s[1]}"),
            _make_win(parent, window_id="ga_12", sentence_indices=(1, 2), text=f"{s[1]} {s[2]}"),
            _make_win(parent, window_id="gb_45", sentence_indices=(4, 5), text=f"{s[4]} {s[5]}"),
            _make_win(parent, window_id="gb_56", sentence_indices=(5, 6), text=f"{s[5]} {s[6]}"),
        )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            if "$914.7 million" in item.text:
                raise AssertionError("Non-blocking Group B must not be merged.")
            return _scores(0.94, 0.03, 0.03)
        if "$870.5 million" in item.text:
            return _scores(0.05, 0.89, 0.06)  # Decisive contra in Group A
        if "$914.7 million" in item.text:
            return _scores(0.25, 0.45, 0.30)  # Non-decisive contra in Group B
        return _scores(0.92, 0.04, 0.04)

    svc, nli = _make_service([passage], scorer, window_builder=two_group_builder)
    res = svc.verify_text(claim, policy=policy)

    atomic = res.claims[0].atomic_claims[0]
    assert len(atomic.overlap_resolutions) == 1
    assert atomic.overlap_resolutions[0].status == "resolved_entailment"
    assert atomic.overlap_resolutions[0].original_window_ids == ["ga_01", "ga_12"]
    # 4 initial windows + 1 merged call for Group A ONLY.
    assert len(nli.evaluated_texts) == 5
    # Group B's non-decisive disagreement is preserved, verdict is SUPPORTED.
    assert atomic.verdict is Verdict.SUPPORTED
    assert atomic.has_conflict is False
    assert atomic.has_disagreement is True


def test_overlap_conflict_resolution_defaults_off_and_reproduces_e1a_when_disabled() -> None:
    from app.core.config import Settings

    assert Settings().enable_overlap_conflict_resolution is False

    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        source_id="47c8600d-2be8-5db3-84db-6fde56249a35",
        chunk_index=3,
        locator={"page_number": 58, "section": "Liquidity"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise AssertionError("E1-B merged NLI must not run when toggle is OFF.")
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            return _scores(0.86, 0.07, 0.07)
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.10, 0.10, 0.80)

    # Default constructor (no flag passed) must keep E1-B OFF.
    nli_default = FakeNLIProvider(scorer)
    svc_default = VerificationPipelineService(
        retrieval_service=FakeRetrievalService([passage]),
        nli_provider=nli_default,
    )
    assert svc_default.enable_overlap_conflict_resolution is False
    res_off = svc_default.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res_off.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic_off = res_off.claims[0].atomic_claims[0]
    assert atomic_off.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic_off.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert atomic_off.has_conflict is True
    assert len(atomic_off.conflicts) == 1
    assert atomic_off.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP
    assert atomic_off.overlap_resolutions == []
    assert len(atomic_off.evidence_items) == 2
    assert all(e.merged_from_window_ids == [] for e in atomic_off.evidence_items)
    assert res_off.stage_latency_ms.overlap_resolution_nli_ms == 0.0
    assert len(nli_default.evaluated_texts) == 2

    # Explicit False also matches E1-A behavior identically.
    svc_explicit_off, nli_explicit_off = _make_service(
        [passage],
        scorer,
        enable_overlap_conflict_resolution=False,
    )
    assert svc_explicit_off.enable_overlap_conflict_resolution is False
    res_explicit_off = svc_explicit_off.verify_text(
        claim, policy=experimental_m16_aggregation_policy()
    )
    assert res_explicit_off.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res_explicit_off.claims[0].atomic_claims[0].overlap_resolutions == []
    assert len(nli_explicit_off.evaluated_texts) == 2


def test_overlap_conflict_resolution_explicitly_on_activates_e1b() -> None:
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        source_id="47c8600d-2be8-5db3-84db-6fde56249a35",
        chunk_index=3,
        locator={"page_number": 58, "section": "Liquidity"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            return _scores(0.93, 0.03, 0.04)
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            return _scores(0.86, 0.07, 0.07)
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.10, 0.10, 0.80)

    svc_on, nli_on = _make_service(
        [passage],
        scorer,
        enable_overlap_conflict_resolution=True,
    )
    assert svc_on.enable_overlap_conflict_resolution is True
    res_on = svc_on.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res_on.overall_verdict is Verdict.SUPPORTED
    atomic_on = res_on.claims[0].atomic_claims[0]
    assert atomic_on.verdict is Verdict.SUPPORTED
    assert atomic_on.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert atomic_on.has_conflict is False
    assert len(atomic_on.overlap_resolutions) == 1
    assert atomic_on.overlap_resolutions[0].status == "resolved_entailment"
    assert len(nli_on.evaluated_texts) == 3


# ---------------------------------------------------------------------------
# E2-D2.1: Real-guard integration tests (no stubbing)
# ---------------------------------------------------------------------------


def test_e2d2_rw_ddog_01_prior_year_contradiction_withheld_before_overlap_resolution() -> None:
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In the prior year ended December 31, 2024, operating cash flow was $870.5 million.",
        source_id="47c8600d-2be8-5db3-84db-6fde56249a35",
        chunk_index=3,
        locator={"page_number": 58, "section": "Liquidity"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise AssertionError("Real E2-D2 guard must withhold prior-year window before E1-B.")
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.86, 0.07, 0.07)

    svc, nli = _make_service([passage], scorer, enable_overlap_conflict_resolution=True)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.SUPPORTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is False
    assert atomic.conflicts == []
    assert atomic.overlap_resolutions == []
    assert len(nli.evaluated_texts) == 2

    contra_ev = [e for e in atomic.evidence_items if e.nli_label is NLILabel.CONTRADICTION]
    assert len(contra_ev) == 1
    assert contra_ev[0].decisive is False
    assert contra_ev[0].nli_scores.contradiction == 0.88
    assert contra_ev[0].contradiction_withheld_reason == "REPORTING_PERIOD_MISMATCH"


def test_e2d2_unscoped_restatement_withheld_before_overlap_resolution() -> None:
    passage = _passage(
        "Datadog reported $1,050.1 million in fiscal 2025. "
        "Operating cash flow was subsequently restated for fiscal 2025. "
        "In the audited restatement note, operating cash flow was $820.0 million.",
        chunk_index=2,
    )
    claim = "Datadog reported operating cash flow of $1,050.1 million in fiscal 2025."

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            raise AssertionError("Real E2-D2 guard must withhold unscoped window before E1-B.")
        if "$820.0 million" in item.text:
            return _scores(0.05, 0.89, 0.06)
        return _scores(0.88, 0.06, 0.06)

    svc, nli = _make_service([passage], scorer, enable_overlap_conflict_resolution=True)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.SUPPORTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is False
    assert atomic.overlap_resolutions == []
    assert len(nli.evaluated_texts) == 2

    contra_ev = [e for e in atomic.evidence_items if e.nli_label is NLILabel.CONTRADICTION]
    assert len(contra_ev) == 1
    assert contra_ev[0].decisive is False
    assert contra_ev[0].contradiction_withheld_reason == "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM"


def test_real_guard_same_metric_same_period_overlap_resolves_preserving_provenance() -> None:
    passage = _passage(
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million. "
        "Operating cash flow for Datadog reflected strong collections in December 2025. "
        "In an updated note for the year ended December 31, 2025, operating cash flow was $870.5 million.",
        source_id="47c8600d-2be8-5db3-84db-6fde56249a35",
        chunk_index=3,
        locator={"page_number": 58, "section": "Liquidity"},
    )
    claim = (
        "For the year ended December 31, 2025, Datadog generated $1,050.1 million "
        "in operating cash flow."
    )

    def scorer(_claim: str, item: EvidenceItem) -> NLIScores:
        strategy = (item.locator or {}).get("strategy")
        if strategy == WINDOW_2_MERGED_OVERLAP_STRATEGY:
            assert item.text.count("strong collections") == 1
            return _scores(0.93, 0.03, 0.04)
        if "$1,050.1 million" in item.text and "$870.5 million" not in item.text:
            return _scores(0.86, 0.07, 0.07)
        if "$870.5 million" in item.text and "$1,050.1 million" not in item.text:
            return _scores(0.05, 0.88, 0.07)
        return _scores(0.10, 0.10, 0.80)

    svc, nli = _make_service([passage], scorer, enable_overlap_conflict_resolution=True)
    res = svc.verify_text(claim, policy=experimental_m16_aggregation_policy())

    assert res.overall_verdict is Verdict.SUPPORTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.has_conflict is False
    assert len(atomic.evidence_items) == 1
    assert len(nli.evaluated_texts) == 3

    ev = atomic.evidence_items[0]
    assert ev.source_id == "47c8600d-2be8-5db3-84db-6fde56249a35"
    assert ev.chunk_index == 3
    assert ev.sentence_indices == [0, 1, 2]
    assert ev.locator["page_number"] == 58
    assert ev.locator["section"] == "Liquidity"
    assert ev.locator["strategy"] == WINDOW_2_MERGED_OVERLAP_STRATEGY
    assert len(ev.merged_from_window_ids) == 2

    assert len(atomic.overlap_resolutions) == 1
    diag = atomic.overlap_resolutions[0]
    assert diag.status == "resolved_entailment"
    assert diag.merged_window_id == ev.window_id
    assert diag.merged_sentence_indices == [0, 1, 2]
    assert set(diag.original_window_ids) == set(ev.merged_from_window_ids)
