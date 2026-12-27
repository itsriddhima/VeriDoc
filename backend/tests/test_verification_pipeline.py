"""Unit and integration tests for the M1.7 end-to-end verification pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys
import threading
import time
from typing import Any

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import get_verification_pipeline_service
from app.main import create_app
from app.schemas.verification import (
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
)
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_windowing import build_window_2_windows
from app.services.nli_provider import NLIInferenceError, NLIModelLoadError
from app.services.vector_store import RetrievedPassage, VectorStoreError
from app.services.verdict_aggregation import (
    ReasonCode,
    experimental_m16_aggregation_policy,
    legacy_aggregation_policy,
)
from app.services.verification_pipeline import (
    ClaimExtractionFailureError,
    PipelineCapacityError,
    PipelineNLIError,
    PipelineRetrievalError,
    VerificationPipelineService,
)


def _passage(
    text: str,
    *,
    source_type: str = "pdf",
    source_id: str = "doc-1",
    chunk_index: int = 0,
    score: float = 0.91,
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
        locator=locator if locator is not None else {"page_number": 1},
    )


def _nli_scores(e: float, c: float, n: float) -> NLIScores:
    return NLIScores(entailment=e, contradiction=c, neutral=n)


class FakeRetrievalService:
    def __init__(
        self,
        passages_by_query: dict[str, list[RetrievedPassage]] | list[RetrievedPassage],
        *,
        error: Exception | None = None,
    ):
        self._data = passages_by_query
        self._error = error
        self.calls: list[str] = []

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        self.calls.append(query)
        if self._error is not None:
            raise self._error
        if isinstance(self._data, list):
            return list(self._data)
        return list(self._data.get(query, []))


class FakeNLIProvider:
    model_id = "cross-encoder/nli-MiniLM2-L6-H768"
    model_revision = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"

    def __init__(
        self,
        scorer: Any,
        *,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ):
        self._scorer = scorer
        self._error = error
        self._delay_seconds = delay_seconds

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        if self._error is not None:
            raise self._error
        results: list[NLIResult] = []
        for item in evidence:
            scores = self._scorer(claim_text, item)
            results.append(
                NLIResult(
                    evidence_id=item.evidence_id,
                    scores=scores,
                    predicted_label=scores.predicted_label(),
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                )
            )
        return tuple(results)


def _make_service(
    passages: dict[str, list[RetrievedPassage]] | list[RetrievedPassage],
    scorer: Any,
    *,
    error: Exception | None = None,
    retrieval_error: Exception | None = None,
    delay_seconds: float = 0.0,
    max_concurrent: int = 4,
) -> VerificationPipelineService:
    return VerificationPipelineService(
        retrieval_service=FakeRetrievalService(passages, error=retrieval_error),  # type: ignore[arg-type]
        nli_provider=FakeNLIProvider(scorer, error=error, delay_seconds=delay_seconds),
        max_concurrent_verifications=max_concurrent,
    )


def test_atomic_supported_claim() -> None:
    svc = _make_service(
        [_passage("Paris is the capital of France. It is located on the Seine.")],
        lambda claim, item: _nli_scores(0.92, 0.03, 0.05),
    )
    res = svc.verify_text("Paris is the capital of France.")
    assert res.overall_verdict is Verdict.SUPPORTED
    assert res.evaluation_status == "experimental_candidate_not_production_approved"
    assert res.window_strategy == "window_2"
    assert res.policy_profile == "experimental_m1_6"
    assert res.policy_thresholds.is_calibrated is False
    assert res.policy_thresholds.min_entailment_probability == 0.80
    assert res.policy_thresholds.min_contradiction_probability == 0.75
    assert res.policy_thresholds.min_conflict_probability == 0.60
    assert res.verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }


def test_atomic_contradicted_claim() -> None:
    svc = _make_service(
        [_passage("The summit was postponed until December.")],
        lambda claim, item: _nli_scores(0.05, 0.88, 0.07),
    )
    res = svc.verify_text("The summit was held in May.")
    assert res.overall_verdict is Verdict.CONTRADICTED
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE


def test_insufficient_evidence_weak_entailment_under_experimental_policy() -> None:
    # 0.65 is decisive under legacy (0.50) but NOT under experimental_m1_6 (0.80).
    svc = _make_service(
        [_passage("The company may launch a product next year.")],
        lambda claim, item: _nli_scores(0.65, 0.10, 0.25),
    )
    exp = svc.verify_text(
        "The company launched a product.",
        policy=experimental_m16_aggregation_policy(),
    )
    assert exp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert exp.claims[0].atomic_claims[0].reason_code is ReasonCode.WEAK_ENTAILMENT_ONLY

    leg = svc.verify_text(
        "The company launched a product.",
        policy=legacy_aggregation_policy(),
    )
    assert leg.overall_verdict is Verdict.SUPPORTED


def test_conflicting_evidence_and_disagreement_distinction() -> None:
    passages = [
        _passage("The study reported an increase in growth.", source_id="doc-a"),
        _passage("The study reported a decline in growth.", source_id="doc-b"),
    ]

    def strong_conflict(claim: str, item: EvidenceItem) -> NLIScores:
        if item.source_id == "doc-a":
            return _nli_scores(0.90, 0.05, 0.05)
        return _nli_scores(0.05, 0.85, 0.10)

    svc = _make_service(passages, strong_conflict)
    res = svc.verify_text("Growth increased.")
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic.has_conflict is True
    assert atomic.has_disagreement is True
    assert len(atomic.conflicts) >= 1

    # Weak disagreement below min_conflict_probability (0.60) is still preserved.
    def weak_disagreement(claim: str, item: EvidenceItem) -> NLIScores:
        if item.source_id == "doc-a":
            return _nli_scores(0.55, 0.20, 0.25)
        return _nli_scores(0.20, 0.52, 0.28)

    svc_weak = _make_service(passages, weak_disagreement)
    res_weak = svc_weak.verify_text("Growth increased.")
    atomic_weak = res_weak.claims[0].atomic_claims[0]
    assert atomic_weak.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert atomic_weak.has_conflict is False
    assert atomic_weak.has_disagreement is True
    assert len(atomic_weak.conflicts) >= 1


def test_compound_claim_all_supported() -> None:
    claim = "Alice joined the board, and Bob approved the budget."
    passages = {
        "Alice joined the board.": [_passage("Alice joined the board in January.")],
        "Bob approved the budget.": [_passage("Bob approved the annual budget.")],
    }
    svc = _make_service(passages, lambda c, i: _nli_scores(0.91, 0.04, 0.05))
    res = svc.verify_text(claim)
    assert res.overall_verdict is Verdict.SUPPORTED
    comp = res.claims[0]
    assert comp.is_decomposed is True
    assert comp.original_claim_text == claim
    assert len(comp.atomic_claims) == 2


def test_compound_claim_one_contradicted() -> None:
    claim = "Alice joined the board, and Bob approved the budget."
    passages = {
        "Alice joined the board.": [_passage("Alice joined the board in January.")],
        "Bob approved the budget.": [_passage("Bob rejected the annual budget.")],
    }

    def scorer(c: str, i: EvidenceItem) -> NLIScores:
        if "Alice" in c:
            return _nli_scores(0.91, 0.04, 0.05)
        return _nli_scores(0.05, 0.89, 0.06)

    svc = _make_service(passages, scorer)
    res = svc.verify_text(claim)
    assert res.overall_verdict is Verdict.CONTRADICTED
    assert res.claims[0].overall_verdict is Verdict.CONTRADICTED


def test_compound_claim_one_insufficient() -> None:
    claim = "Alice joined the board, and Bob approved the budget."
    passages = {
        "Alice joined the board.": [_passage("Alice joined the board in January.")],
        "Bob approved the budget.": [],
    }
    svc = _make_service(passages, lambda c, i: _nli_scores(0.91, 0.04, 0.05))
    res = svc.verify_text(claim)
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.claims[0].overall_verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_duplicate_and_overlapping_windows() -> None:
    text = (
        "Sentence one states alpha. "
        "Sentence two states beta. "
        "Sentence three states gamma."
    )
    passages = [
        _passage(text, source_id="doc-1", chunk_index=0),
        _passage(text, source_id="doc-1", chunk_index=0),
    ]
    svc = _make_service(passages, lambda c, i: _nli_scores(0.92, 0.03, 0.05))
    res = svc.verify_text("Sentence two states beta.")
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.duplicates_collapsed >= 1
    assert atomic.independent_supporting_sources == 1
    assert len(atomic.overlap_groups) == 1
    assert any(ev.is_overlapping for ev in atomic.evidence_items)


def test_multiple_sources() -> None:
    passages = [
        _passage("Water boils at 100C.", source_type="pdf", source_id="src-1"),
        _passage("Water boils at 100C at sea level.", source_type="web", source_id="src-2"),
    ]
    svc = _make_service(passages, lambda c, i: _nli_scores(0.90, 0.05, 0.05))
    res = svc.verify_text("Water boils at 100C.")
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.independent_supporting_sources == 2
    assert len(atomic.sources) == 2


def test_empty_retrieval_results() -> None:
    svc = _make_service([], lambda c, i: _nli_scores(0.90, 0.05, 0.05))
    res = svc.verify_text("Unverified claim.")
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.claims[0].atomic_claims[0].reason_code is ReasonCode.NO_EVIDENCE


def test_nli_provider_failure_raises_not_insufficient() -> None:
    svc = _make_service(
        [_passage("Some claim evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        error=NLIInferenceError("ONNX runtime failure"),
    )
    with pytest.raises(PipelineNLIError) as exc_info:
        svc.verify_text("Some claim.")
    assert exc_info.value.is_model_load_error is False


def test_invalid_or_empty_claim_extraction() -> None:
    svc = _make_service([], lambda c, i: _nli_scores(0.9, 0.05, 0.05))
    with pytest.raises(ClaimExtractionFailureError):
        svc.verify_text("   ")


def test_model_load_failure_sanitizes_local_path() -> None:
    svc = _make_service(
        [_passage("A claim evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        error=NLIModelLoadError(
            r"Missing model file at C:\Users\Riddhi\secret\model.onnx"
        ),
    )
    with pytest.raises(PipelineNLIError) as exc_info:
        svc.verify_text("A claim.")
    assert exc_info.value.is_model_load_error is True
    assert "C:\\Users\\Riddhi" not in str(exc_info.value)
    assert "model.onnx" not in str(exc_info.value)
    assert str(exc_info.value) == "Verification model is temporarily unavailable."


def test_concurrent_verification_requests_bounded_capacity() -> None:
    svc = _make_service(
        [_passage("A claim evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        delay_seconds=0.15,
        max_concurrent=1,
    )
    errors: list[Exception] = []
    results: list[Any] = []

    def worker() -> None:
        try:
            results.append(svc.verify_text("A claim."))
        except Exception as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    time.sleep(0.02)
    t2.start()
    t1.join()
    t2.join()

    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], PipelineCapacityError)


def test_provenance_preservation_end_to_end() -> None:
    p = _passage(
        "Alpha happened in 2024. Beta happened in 2025. Gamma happened in 2026.",
        source_type="pdf",
        source_id="doc-prov-99",
        chunk_index=3,
        score=0.876,
        locator_type="pdf_page",
        locator={"page_number": 7},
    )
    parent_ev = EvidenceItem.from_retrieved_passage(p)
    expected_windows = build_window_2_windows(parent_ev)

    svc = _make_service([p], lambda c, i: _nli_scores(0.93, 0.02, 0.05))
    res = svc.verify_text("Beta happened in 2025.")
    items = res.claims[0].atomic_claims[0].evidence_items
    # Strict-subset focusing drops the neighbouring sentences ("Alpha ... 2024.",
    # "Gamma ... 2026.") that match only the shared verb "happened", and the
    # pipeline deduplicates the two identical focused windows into one record.
    assert len(items) == 1
    rec = items[0]
    assert rec.parent_evidence_id == parent_ev.evidence_id
    assert rec.source_type == "pdf"
    assert rec.source_id == "doc-prov-99"
    assert rec.chunk_index == 3
    assert rec.retrieval_score == pytest.approx(0.876)
    assert rec.locator is not None
    assert rec.locator["page_number"] == 7
    assert rec.locator["strategy"] == "window_2_focused"
    assert rec.text == "Beta happened in 2025."
    assert rec.nli_label is NLILabel.ENTAILMENT
    assert rec.model_id == FakeNLIProvider.model_id
    assert rec.model_revision == FakeNLIProvider.model_revision
    assert len(expected_windows) == 2


def test_api_verify_endpoint_success_and_error_mapping() -> None:
    app = create_app()
    fake_svc = _make_service(
        [_passage("Paris is the capital of France.")],
        lambda c, i: _nli_scores(0.94, 0.02, 0.04),
    )
    app.dependency_overrides[get_verification_pipeline_service] = lambda: fake_svc
    client = TestClient(app)

    resp = client.post(
        "/api/v1/verify",
        json={
            "response_text": "Paris is the capital of France.",
            "policy_profile": "experimental_m1_6",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["overall_verdict"] == "SUPPORTED"
    assert body["evaluation_status"] == "experimental_candidate_not_production_approved"
    assert "stage_latency_ms" in body

    fail_svc = _make_service(
        [_passage("Paris is the capital of France.")],
        lambda c, i: _nli_scores(0.94, 0.02, 0.04),
        error=NLIModelLoadError(r"Cannot load C:\secret\model.onnx"),
    )
    app.dependency_overrides[get_verification_pipeline_service] = lambda: fail_svc
    fail_resp = client.post(
        "/api/v1/verify",
        json={"response_text": "Paris is the capital of France."},
    )
    assert fail_resp.status_code == 503
    assert "C:\\secret" not in fail_resp.text


# ---------------------------------------------------------------------------
# M1.7.2: Compound-claim safety regression tests
# ---------------------------------------------------------------------------


def test_unsplittable_compound_claim_single_clause_evidence_cannot_support() -> None:
    claim = "Alice visited Rome while Bob stayed home."
    svc = _make_service(
        [_passage("Alice visited Rome last summer.")],
        lambda c, i: _nli_scores(0.93, 0.03, 0.04),
    )
    res = svc.verify_text(claim)
    comp = res.claims[0]
    assert comp.is_decomposed is False
    assert comp.decomposition_limitation is not None
    assert comp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert comp.decomposition_limitation in comp.overall_reason


def test_unsplittable_compound_claim_with_supportive_evidence_is_insufficient() -> None:
    claim = "Alice expanded the team and reduced quarterly burn."
    svc = _make_service(
        [_passage("Alice expanded the team and reduced quarterly burn in Q2.")],
        lambda c, i: _nli_scores(0.96, 0.02, 0.02),
    )
    res = svc.verify_text(claim)
    comp = res.claims[0]
    assert comp.is_decomposed is False
    assert comp.decomposition_limitation is not None
    assert comp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert comp.decomposition_limitation in comp.overall_reason


def test_unsplittable_compound_claim_preserves_contradiction() -> None:
    claim = "Alice expanded the team and reduced quarterly burn."
    svc = _make_service(
        [_passage("Alice froze hiring and increased quarterly burn.")],
        lambda c, i: _nli_scores(0.03, 0.92, 0.05),
    )
    res = svc.verify_text(claim)
    comp = res.claims[0]
    assert comp.is_decomposed is False
    assert comp.decomposition_limitation is not None
    assert comp.overall_verdict is Verdict.CONTRADICTED
    assert res.overall_verdict is Verdict.CONTRADICTED


def test_fully_decomposed_compound_all_supported_still_supported() -> None:
    claim = "Alice joined the board, and Bob approved the budget."
    passages = {
        "Alice joined the board.": [_passage("Alice joined the board in January.")],
        "Bob approved the budget.": [_passage("Bob approved the annual budget.")],
    }
    svc = _make_service(passages, lambda c, i: _nli_scores(0.92, 0.03, 0.05))
    res = svc.verify_text(claim)
    comp = res.claims[0]
    assert comp.is_decomposed is True
    assert comp.decomposition_limitation is None
    assert comp.overall_verdict is Verdict.SUPPORTED
    assert res.overall_verdict is Verdict.SUPPORTED


def test_fully_decomposed_compound_one_unsupported_is_insufficient() -> None:
    claim = "Alice joined the board, and Bob approved the budget."
    passages = {
        "Alice joined the board.": [_passage("Alice joined the board in January.")],
        "Bob approved the budget.": [_passage("The budget review is scheduled next month.")],
    }

    def scorer(c: str, i: EvidenceItem) -> NLIScores:
        if "Alice" in c:
            return _nli_scores(0.92, 0.03, 0.05)
        return _nli_scores(0.10, 0.05, 0.85)

    svc = _make_service(passages, scorer)
    res = svc.verify_text(claim)
    comp = res.claims[0]
    assert comp.is_decomposed is True
    assert comp.decomposition_limitation is None
    assert comp.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE


# ---------------------------------------------------------------------------
# M1.7.2: API error disclosure safety tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_secret_msg,forbidden_tokens",
    [
        (
            r"Failed reading C:\Users\Riddhi\models\secret.onnx and /etc/veridoc/keys/prod.pem",
            [r"C:\Users\Riddhi", "secret.onnx", "/etc/veridoc/keys/prod.pem"],
        ),
        (
            "Connection failed: postgresql://admin:password=secret@db.internal:5432/veridoc",
            ["password=secret", "postgresql://", "db.internal"],
        ),
        (
            "Auth rejected for api_key=sk-live-secret-token-12345 Bearer eyJhbGciOiJIUzI1NiJ9",
            ["sk-live-secret-token-12345", "eyJhbGciOiJIUzI1NiJ9"],
        ),
        (
            "Upstream unreachable at qdrant-prod-01.internal.corp:6333/collections/docs",
            ["qdrant-prod-01.internal.corp", "6333"],
        ),
    ],
)
def test_api_never_discloses_sensitive_exception_details(
    raw_secret_msg: str,
    forbidden_tokens: list[str],
) -> None:
    app = create_app()
    client = TestClient(app)

    # Test NLI error path
    nli_fail_svc = _make_service(
        [_passage("Some claim evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        error=NLIInferenceError(raw_secret_msg),
    )
    app.dependency_overrides[get_verification_pipeline_service] = lambda: nli_fail_svc
    resp_nli = client.post(
        "/api/v1/verify",
        json={"response_text": "Some claim."},
    )
    assert resp_nli.status_code == 502
    assert resp_nli.json()["detail"] == "Verification inference failed."
    for token in forbidden_tokens:
        assert token not in resp_nli.text

    # Test retrieval error path
    ret_fail_svc = _make_service(
        [_passage("Some evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        retrieval_error=EmbeddingProviderError(raw_secret_msg),
    )
    app.dependency_overrides[get_verification_pipeline_service] = lambda: ret_fail_svc
    resp_ret = client.post(
        "/api/v1/verify",
        json={"response_text": "Some claim."},
    )
    assert resp_ret.status_code == 502
    assert resp_ret.json()["detail"] == "Evidence embedding service failed."
    for token in forbidden_tokens:
        assert token not in resp_ret.text


# ---------------------------------------------------------------------------
# M1.7.2: Typed retrieval error handling & semaphore release tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "underlying_exc,expected_kind,expected_unexpected,expected_status",
    [
        (ValueError("top_k must be positive"), "invalid_input", False, 422),
        (EmbeddingProviderError("ollama timeout"), "embedding_error", False, 502),
        (VectorStoreError("qdrant locked"), "vector_store_error", False, 503),
        (RuntimeError("unexpected bug"), "unexpected", True, 500),
    ],
)
def test_retrieval_errors_wrapped_typed_and_mapped(
    underlying_exc: Exception,
    expected_kind: str,
    expected_unexpected: bool,
    expected_status: int,
) -> None:
    svc = _make_service(
        [_passage("Evidence text.")],
        lambda c, i: _nli_scores(0.9, 0.05, 0.05),
        retrieval_error=underlying_exc,
    )
    with pytest.raises(PipelineRetrievalError) as exc_info:
        svc.verify_text("A claim.")
    assert exc_info.value.error_kind == expected_kind
    assert exc_info.value.is_unexpected is expected_unexpected
    assert exc_info.value.__cause__ is underlying_exc

    app = create_app()
    app.dependency_overrides[get_verification_pipeline_service] = lambda: svc
    client = TestClient(app)
    resp = client.post("/api/v1/verify", json={"response_text": "A claim."})
    assert resp.status_code == expected_status
    assert str(underlying_exc) not in resp.text


def test_semaphore_released_after_retrieval_failure() -> None:
    retrieval = FakeRetrievalService(
        [_passage("Second claim succeeds in evidence.")],
        error=VectorStoreError("temporary failure"),
    )
    svc = VerificationPipelineService(
        retrieval_service=retrieval,  # type: ignore[arg-type]
        nli_provider=FakeNLIProvider(lambda c, i: _nli_scores(0.92, 0.03, 0.05)),
        max_concurrent_verifications=1,
    )
    with pytest.raises(PipelineRetrievalError):
        svc.verify_text("First claim fails.")

    # Clear the error and verify the single semaphore permit was released.
    retrieval._error = None
    res = svc.verify_text("Second claim succeeds.")
    assert res.overall_verdict is Verdict.SUPPORTED


# ---------------------------------------------------------------------------
# M1.7.2: Evidence window ID parity tests (production vs benchmark)
# ---------------------------------------------------------------------------


def test_evidence_window_id_parity_with_benchmark_builder() -> None:
    bench_scripts = str(Path(__file__).resolve().parents[2] / "benchmarks" / "scripts")
    if bench_scripts not in sys.path:
        sys.path.insert(0, bench_scripts)
    from evidence_granularity import (  # type: ignore[import-not-found]
        GranularityStrategy,
        build_evidence_windows,
    )

    fixtures = [
        _passage(
            "Sentence one states alpha. Sentence two states beta. Sentence three states gamma.",
            source_type="pdf",
            source_id="doc-parity-1",
            chunk_index=2,
            score=0.84,
            locator_type="pdf_page",
            locator={"page_number": 5},
        ),
        _passage(
            "Short single sentence evidence.",
            source_type="web",
            source_id="doc-parity-2",
            chunk_index=0,
            score=0.73,
            locator_type="url",
            locator={"url": "https://example.org/doc"},
        ),
    ]

    for p in fixtures:
        parent_ev = EvidenceItem.from_retrieved_passage(p)
        prod_windows = build_window_2_windows(parent_ev)
        bench_windows = build_evidence_windows(parent_ev, GranularityStrategy.WINDOW_2)
        assert len(prod_windows) == len(bench_windows)
        for pw, bw in zip(prod_windows, bench_windows):
            assert pw.window_id == bw.window_id
            assert pw.parent_evidence_id == bw.original_evidence_id
            assert pw.text == bw.text
            assert pw.sentence_indices == bw.sentence_indices
            assert pw.chunk_index == bw.chunk_index
            assert pw.is_overlapping == bw.is_overlapping
            # Production must continue preserving actual retrieval metadata.
            assert pw.source_type == p.source_type
            assert pw.retrieval_score == pytest.approx(p.score)
            assert pw.locator_type == p.locator_type
            assert pw.locator == p.locator


def test_compound_verdicts_summary_unsplittable_compound_claim() -> None:
    svc = _make_service(
        [_passage("Alice visited Rome last summer.")],
        lambda claim, item: _nli_scores(0.92, 0.03, 0.05),
    )
    res = svc.verify_text("Alice visited Rome while Bob stayed home.")
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.claims[0].decomposition_limitation is not None
    assert res.claims[0].overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }
    assert res.compound_verdicts_summary == {
        "SUPPORTED": 0,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 1,
    }


def test_compound_verdicts_summary_decomposed_all_supported() -> None:
    svc = _make_service(
        [_passage("Alice joined the board. Bob approved the budget.")],
        lambda claim, item: _nli_scores(0.92, 0.03, 0.05),
    )
    res = svc.verify_text("Alice joined the board, and Bob approved the budget.")
    assert res.overall_verdict is Verdict.SUPPORTED
    assert res.claims[0].is_decomposed is True
    assert res.claims[0].overall_verdict is Verdict.SUPPORTED
    assert res.verdicts_summary == {
        "SUPPORTED": 2,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }
    assert res.compound_verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 0,
    }


def test_compound_verdicts_summary_decomposed_one_insufficient() -> None:
    def score_fn(claim: str, item: object) -> NLIScores:
        if "Alice" in claim:
            return _nli_scores(0.92, 0.03, 0.05)
        return _nli_scores(0.40, 0.10, 0.50)

    svc = _make_service(
        [_passage("Alice joined the board.")],
        score_fn,
    )
    res = svc.verify_text("Alice joined the board, and Bob approved the budget.")
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.claims[0].is_decomposed is True
    assert res.claims[0].overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res.verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 1,
    }
    assert res.compound_verdicts_summary == {
        "SUPPORTED": 0,
        "CONTRADICTED": 0,
        "INSUFFICIENT_EVIDENCE": 1,
    }


def test_compound_verdicts_summary_with_contradicted_component() -> None:
    def score_fn(claim: str, item: object) -> NLIScores:
        if "Alice" in claim:
            return _nli_scores(0.92, 0.03, 0.05)
        return _nli_scores(0.05, 0.88, 0.07)

    svc = _make_service(
        [_passage("Alice joined the board. Bob rejected the budget.")],
        score_fn,
    )
    res = svc.verify_text("Alice joined the board, and Bob approved the budget.")
    assert res.overall_verdict is Verdict.CONTRADICTED
    assert res.claims[0].is_decomposed is True
    assert res.claims[0].overall_verdict is Verdict.CONTRADICTED
    assert res.verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 1,
        "INSUFFICIENT_EVIDENCE": 0,
    }
    assert res.compound_verdicts_summary == {
        "SUPPORTED": 0,
        "CONTRADICTED": 1,
        "INSUFFICIENT_EVIDENCE": 0,
    }


def test_compound_verdicts_summary_multiple_claims_mixed_verdicts() -> None:
    def score_fn(claim: str, item: object) -> NLIScores:
        if "Paris" in claim:
            return _nli_scores(0.92, 0.03, 0.05)
        if "Berlin" in claim:
            return _nli_scores(0.05, 0.88, 0.07)
        return _nli_scores(0.40, 0.10, 0.50)

    svc = _make_service(
        [_passage("Paris is the capital of France. Berlin is the capital of Germany.")],
        score_fn,
    )
    res = svc.verify_text(
        "Paris is the capital of France. "
        "Berlin is the capital of Spain. "
        "Atlantis is in the Pacific."
    )
    assert res.overall_verdict is Verdict.CONTRADICTED
    assert res.verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 1,
        "INSUFFICIENT_EVIDENCE": 1,
    }
    assert res.compound_verdicts_summary == {
        "SUPPORTED": 1,
        "CONTRADICTED": 1,
        "INSUFFICIENT_EVIDENCE": 1,
    }


def test_relevance_gate_retains_contradictory_evidence_for_two_anchor_claims() -> None:
    svc_growth = _make_service(
        [_passage("The study reported a decline in growth.")],
        lambda c, i: _nli_scores(0.04, 0.90, 0.06),
    )
    res_growth = svc_growth.verify_text("Growth increased.")
    assert res_growth.overall_verdict is Verdict.CONTRADICTED
    atomic_growth = res_growth.claims[0].atomic_claims[0]
    assert atomic_growth.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE
    assert atomic_growth.relevant_windows == 1
    assert len(atomic_growth.rejected_evidence) == 0

    svc_summit = _make_service(
        [_passage("The summit was postponed until December.")],
        lambda c, i: _nli_scores(0.05, 0.88, 0.07),
    )
    res_summit = svc_summit.verify_text("The summit was held in May.")
    assert res_summit.overall_verdict is Verdict.CONTRADICTED
    assert res_summit.claims[0].atomic_claims[0].relevant_windows == 1


def test_relevance_gate_still_rejects_irrelevant_evidence_conservatively() -> None:
    nli_calls = 0

    def counting_scorer(claim: str, item: EvidenceItem) -> NLIScores:
        nonlocal nli_calls
        nli_calls += 1
        return _nli_scores(0.95, 0.02, 0.03)

    svc = _make_service(
        [_passage("Quarterly revenue rose by 12% in Q3.")],
        counting_scorer,
    )
    res = svc.verify_text("The summit was held in May.")
    assert res.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = res.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.NO_RELEVANT_EVIDENCE
    assert atomic.relevant_windows == 0
    assert len(atomic.rejected_evidence) == 1
    assert nli_calls == 0

    # 3-anchor claim ("Alpha happened in 2024.") still rejects 1-of-3 match.
    svc_partial = _make_service(
        [_passage("Beta happened in 2025. Gamma happened in 2026.")],
        counting_scorer,
    )
    res_partial = svc_partial.verify_text("Alpha happened in 2024.")
    assert res_partial.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert res_partial.claims[0].atomic_claims[0].reason_code is ReasonCode.NO_RELEVANT_EVIDENCE
    assert nli_calls == 0


def test_duplicate_relevant_windows_collapsed_without_duplicate_nli_calls() -> None:
    nli_calls = 0

    def counting_scorer(claim: str, item: EvidenceItem) -> NLIScores:
        nonlocal nli_calls
        nli_calls += 1
        return _nli_scores(0.92, 0.03, 0.05)

    text = "Alpha happened in 2024. Beta happened in 2025. Gamma happened in 2026."
    passages = [
        _passage(text, source_id="doc-1", chunk_index=0),
        _passage(text, source_id="doc-1", chunk_index=0),
    ]
    svc = _make_service(passages, counting_scorer)
    res = svc.verify_text("Alpha happened in 2024.")
    atomic = res.claims[0].atomic_claims[0]
    assert res.overall_verdict is Verdict.SUPPORTED
    # Each passage produces 2 candidate windows (4 total): 2 relevant (duplicates of win1), 2 rejected (win2).
    assert atomic.candidate_windows == 4
    assert atomic.relevant_windows == 2
    assert len(atomic.rejected_evidence) == 2
    assert atomic.relevant_windows + len(atomic.rejected_evidence) == atomic.candidate_windows
    assert atomic.duplicates_collapsed == 1
    assert nli_calls == 1
