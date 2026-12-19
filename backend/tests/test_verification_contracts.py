"""Unit tests for M1.1-B verification contracts."""

import math

import pytest
from pydantic import ValidationError

from app.schemas.verification import (
    NLI_SCORE_SUM_TOLERANCE,
    ClaimVerificationResult,
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
    derive_evidence_id,
)
from app.services.vector_store import RetrievedPassage


def _sample_evidence(**overrides) -> EvidenceItem:
    payload = {
        "text": "The museum opened in 1924.",
        "source_type": "pdf",
        "source_id": "doc-123",
        "evidence_id": "pdf:doc-123:p1:c0",
        "chunk_index": 0,
        "locator_type": "page",
        "locator": {"page_number": 1},
        "retrieval_score": 0.87,
    }
    payload.update(overrides)
    return EvidenceItem(**payload)


def _sample_nli_result(**overrides) -> NLIResult:
    scores = NLIScores(entailment=0.9, contradiction=0.05, neutral=0.05)
    payload = {
        "scores": scores,
        "predicted_label": NLILabel.ENTAILMENT,
        "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
        "model_revision": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
    }
    payload.update(overrides)
    return NLIResult(**payload)


def test_verdict_enum_values():
    assert [v.value for v in Verdict] == [
        "SUPPORTED",
        "CONTRADICTED",
        "INSUFFICIENT_EVIDENCE",
    ]


def test_nli_label_enum_values():
    assert [label.value for label in NLILabel] == [
        "entailment",
        "contradiction",
        "neutral",
    ]


@pytest.mark.parametrize("bad_verdict", ["TRUE", "FALSE", "REFUTED", "supported", ""])
def test_rejects_invalid_verdict_values(bad_verdict):
    with pytest.raises(ValidationError):
        ClaimVerificationResult(
            claim_text="The museum opened in 1924.",
            verdict=bad_verdict,
            reason="invalid_test",
        )


@pytest.mark.parametrize("bad_label", ["ENTAILMENT", "supported", "unknown", ""])
def test_rejects_invalid_nli_label_values(bad_label):
    with pytest.raises(ValidationError):
        NLIResult(
            scores=NLIScores(entailment=0.8, contradiction=0.1, neutral=0.1),
            predicted_label=bad_label,
            model_id="model",
            model_revision="rev",
        )


def test_valid_nli_scores_within_tolerance():
    scores = NLIScores(entailment=0.99631, contradiction=0.000394, neutral=0.003296)
    assert scores.predicted_label() == NLILabel.ENTAILMENT

    # Exactly within 1e-6 tolerance.
    edge_scores = NLIScores(
        entailment=0.5 + (NLI_SCORE_SUM_TOLERANCE * 0.5),
        contradiction=0.25,
        neutral=0.25,
    )
    assert abs(
        edge_scores.entailment + edge_scores.contradiction + edge_scores.neutral - 1.0
    ) <= NLI_SCORE_SUM_TOLERANCE


@pytest.mark.parametrize(
    ("e", "c", "n"),
    [
        (-0.1, 0.6, 0.5),
        (1.1, 0.0, 0.0),
        (math.nan, 0.5, 0.5),
        (math.inf, 0.0, 0.0),
        (-math.inf, 1.0, 0.0),
        (True, 0.0, 0.0),
        (False, 0.5, 0.5),
        ("0.5", 0.25, 0.25),
        (None, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.3, 0.3, 0.3),
        (0.5 + 2e-6, 0.25, 0.25),
        (0.5 - 2e-6, 0.25, 0.25),
    ],
)
def test_rejects_invalid_nli_scores(e, c, n):
    with pytest.raises(ValidationError):
        NLIScores(entailment=e, contradiction=c, neutral=n)


def test_predicted_label_consistency_and_mismatch_rejection():
    scores = NLIScores(entailment=0.1, contradiction=0.8, neutral=0.1)
    result = NLIResult(
        scores=scores,
        predicted_label=NLILabel.CONTRADICTION,
        model_id="cross-encoder/nli-deberta-v3-small",
        model_revision="fa2804872c3b4bd748f38c0185cc85775361e735",
    )
    assert result.predicted_label == NLILabel.CONTRADICTION

    with pytest.raises(ValidationError, match="does not match"):
        NLIResult(
            scores=scores,
            predicted_label=NLILabel.ENTAILMENT,
            model_id="cross-encoder/nli-deberta-v3-small",
            model_revision="fa2804872c3b4bd748f38c0185cc85775361e735",
        )


def test_deterministic_tie_breaking_prefers_conservative_label():
    # Exact tie between entailment and neutral -> neutral wins.
    entail_neutral_tie = NLIScores(entailment=0.45, contradiction=0.10, neutral=0.45)
    assert entail_neutral_tie.predicted_label() == NLILabel.NEUTRAL

    # Exact tie between entailment and contradiction -> contradiction wins.
    entail_contra_tie = NLIScores(entailment=0.45, contradiction=0.45, neutral=0.10)
    assert entail_contra_tie.predicted_label() == NLILabel.CONTRADICTION

    # Exact tie between contradiction and neutral -> neutral wins.
    contra_neutral_tie = NLIScores(entailment=0.10, contradiction=0.45, neutral=0.45)
    assert contra_neutral_tie.predicted_label() == NLILabel.NEUTRAL

    # Non-conservative choice on tie is rejected by NLIResult.
    with pytest.raises(ValidationError, match="does not match"):
        NLIResult(
            scores=entail_contra_tie,
            predicted_label=NLILabel.ENTAILMENT,
            model_id="model",
            model_revision="rev",
        )


def test_evidence_item_preserves_metadata_and_separates_retrieval_score():
    pdf_passage = RetrievedPassage(
        text="Water boils at 100 degrees Celsius.",
        source_type="pdf",
        source_id="doc-water",
        chunk_index=2,
        score=0.92,
        locator_type="page",
        locator={"page_number": 3},
    )
    pdf_item = EvidenceItem.from_retrieved_passage(pdf_passage)
    assert pdf_item.source_type == "pdf"
    assert pdf_item.source_id == "doc-water"
    assert pdf_item.chunk_index == 2
    assert pdf_item.locator_type == "page"
    assert pdf_item.locator == {"page_number": 3}
    assert pdf_item.retrieval_score == pytest.approx(0.92)
    assert pdf_item.evidence_id == "pdf:doc-water:p3:c2"
    assert not hasattr(pdf_item, "entailment")
    assert not hasattr(pdf_item, "nli_scores")

    web_passage = RetrievedPassage(
        text="Water boils at 100 Celsius at sea level.",
        source_type="web",
        source_id="web-1",
        chunk_index=0,
        score=-0.15,
        locator_type="url",
        locator={"url": "https://example.com/water"},
    )
    web_item = EvidenceItem.from_retrieved_passage(web_passage)
    assert web_item.source_type == "web"
    assert web_item.source_id == "web-1"
    assert web_item.locator_type == "url"
    assert web_item.locator == {"url": "https://example.com/water"}
    assert web_item.retrieval_score == pytest.approx(-0.15)
    assert web_item.evidence_id == "web:web-1:c0"


def test_derive_evidence_id_is_deterministic_metadata_key_not_qdrant_uuid():
    passage = RetrievedPassage(
        text="Fact.",
        source_type="pdf",
        source_id="doc-1",
        chunk_index=0,
        score=0.5,
        locator_type="page",
        locator={"page_number": 1},
    )
    first = derive_evidence_id(passage)
    second = derive_evidence_id(passage)
    assert first == second == "pdf:doc-1:p1:c0"
    assert "doc-1" in first


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, "0.5", None])
def test_evidence_item_rejects_invalid_retrieval_score(bad_score):
    with pytest.raises(ValidationError):
        _sample_evidence(retrieval_score=bad_score)


def test_claim_verification_result_valid_and_conflict_metadata():
    result = ClaimVerificationResult(
        claim_text="The museum opened in 1924.",
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        evidence=[_sample_evidence()],
        nli_results=[_sample_nli_result()],
        has_conflicting_evidence=True,
        reason="conflicting_evidence",
    )
    assert result.verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert result.has_conflicting_evidence is True
    assert result.reason == "conflicting_evidence"
    assert len(result.evidence) == 1
    assert len(result.nli_results) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"claim_text": "   ", "verdict": Verdict.SUPPORTED, "reason": "ok"},
        {"claim_text": "Claim.", "verdict": Verdict.SUPPORTED, "reason": "  "},
        {
            "claim_text": "Claim.",
            "verdict": Verdict.SUPPORTED,
            "reason": "ok",
            "unexpected_field": 123,
        },
    ],
)
def test_claim_verification_result_rejects_invalid_inputs(kwargs):
    with pytest.raises(ValidationError):
        ClaimVerificationResult(**kwargs)
