"""Unit tests for verification contracts (M1.1-B and M1.1-B.1 hardening)."""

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


MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"
MODEL_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"


def _passage(**overrides) -> RetrievedPassage:
    payload = {
        "text": "The museum opened in 1924.",
        "source_type": "pdf",
        "source_id": "doc-123",
        "chunk_index": 0,
        "score": 0.87,
        "locator_type": "page",
        "locator": {"page_number": 1},
    }
    payload.update(overrides)
    return RetrievedPassage(**payload)


def _evidence(**overrides) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(_passage(**overrides))


def _evidence_kwargs(**overrides) -> dict:
    """Valid direct-construction kwargs, with an evidence_id derived from them."""
    kwargs = _evidence().model_dump()
    kwargs.update(overrides)
    return kwargs


def _nli_result(evidence_id: str, **overrides) -> NLIResult:
    payload = {
        "evidence_id": evidence_id,
        "scores": NLIScores(entailment=0.9, contradiction=0.05, neutral=0.05),
        "predicted_label": NLILabel.ENTAILMENT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
    }
    payload.update(overrides)
    return NLIResult(**payload)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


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
        _nli_result(
            "ev1_x",
            scores=NLIScores(entailment=0.8, contradiction=0.1, neutral=0.1),
            predicted_label=bad_label,
        )


# ---------------------------------------------------------------------------
# NLI scores
# ---------------------------------------------------------------------------


def test_valid_nli_scores_within_tolerance():
    scores = NLIScores(entailment=0.99631, contradiction=0.000394, neutral=0.003296)
    assert scores.predicted_label() == NLILabel.ENTAILMENT

    edge_scores = NLIScores(
        entailment=0.5 + (NLI_SCORE_SUM_TOLERANCE * 0.5),
        contradiction=0.25,
        neutral=0.25,
    )
    assert edge_scores.entailment == 0.5 + (NLI_SCORE_SUM_TOLERANCE * 0.5)


def test_nli_scores_accept_integer_boundaries():
    scores = NLIScores(entailment=1, contradiction=0, neutral=0)
    assert scores.entailment == 1.0
    assert isinstance(scores.entailment, float)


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


def test_nli_scores_are_frozen():
    scores = NLIScores(entailment=0.8, contradiction=0.1, neutral=0.1)
    with pytest.raises(ValidationError):
        scores.entailment = 0.1


def test_predicted_label_consistency_and_mismatch_rejection():
    scores = NLIScores(entailment=0.1, contradiction=0.8, neutral=0.1)
    result = _nli_result("ev1_x", scores=scores, predicted_label=NLILabel.CONTRADICTION)
    assert result.predicted_label == NLILabel.CONTRADICTION

    with pytest.raises(ValidationError, match="does not match"):
        _nli_result("ev1_x", scores=scores, predicted_label=NLILabel.ENTAILMENT)


def test_deterministic_tie_breaking_prefers_conservative_label():
    assert (
        NLIScores(entailment=0.45, contradiction=0.10, neutral=0.45).predicted_label()
        == NLILabel.NEUTRAL
    )
    entail_contra_tie = NLIScores(entailment=0.45, contradiction=0.45, neutral=0.10)
    assert entail_contra_tie.predicted_label() == NLILabel.CONTRADICTION
    assert (
        NLIScores(entailment=0.10, contradiction=0.45, neutral=0.45).predicted_label()
        == NLILabel.NEUTRAL
    )
    third = 1 / 3
    assert (
        NLIScores(entailment=third, contradiction=third, neutral=third).predicted_label()
        == NLILabel.NEUTRAL
    )

    with pytest.raises(ValidationError, match="does not match"):
        _nli_result("ev1_x", scores=entail_contra_tie, predicted_label=NLILabel.ENTAILMENT)


@pytest.mark.parametrize("field", ["evidence_id", "model_id", "model_revision"])
@pytest.mark.parametrize("bad_value", ["", "   ", " padded", None, 7])
def test_nli_result_rejects_invalid_identifiers(field, bad_value):
    kwargs = {
        "evidence_id": "ev1_x",
        "scores": NLIScores(entailment=0.9, contradiction=0.05, neutral=0.05),
        "predicted_label": NLILabel.ENTAILMENT,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
    }
    kwargs[field] = bad_value
    with pytest.raises(ValidationError):
        NLIResult(**kwargs)


def test_nli_result_rejects_extra_fields():
    with pytest.raises(ValidationError):
        _nli_result("ev1_x", confidence=0.9)


# ---------------------------------------------------------------------------
# Evidence identity (F1)
# ---------------------------------------------------------------------------


def test_evidence_id_is_deterministic_and_versioned():
    first = derive_evidence_id(_passage())
    second = derive_evidence_id(_passage())
    assert first == second
    assert first.startswith("ev1_")
    assert len(first) == len("ev1_") + 64


def test_evidence_id_ignores_retrieval_score():
    assert derive_evidence_id(_passage(score=0.1)) == derive_evidence_id(
        _passage(score=0.9)
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        # Former colon-format collision: "pdf:a:p1:c0" for both passages.
        (
            {"source_id": "a:p1", "locator_type": None, "locator": None},
            {"source_id": "a", "locator_type": "page", "locator": {"page_number": 1}},
        ),
        # Delimiter moved between source_type and source_id.
        (
            {"source_type": "web:x", "source_id": "y", "locator": None},
            {"source_type": "web", "source_id": "x:y", "locator": None},
        ),
        # Same position and source, different source type.
        ({"source_type": "pdf"}, {"source_type": "web"}),
        # Same source, different chunk or page.
        ({"chunk_index": 0}, {"chunk_index": 1}),
        ({"locator": {"page_number": 1}}, {"locator": {"page_number": 2}}),
        # Same location, different content.
        ({"text": "The museum opened in 1924."}, {"text": "The museum opened in 1931."}),
        # Web locator differences.
        (
            {"source_type": "web", "locator_type": "url", "locator": {"url": "https://a.example/x"}},
            {"source_type": "web", "locator_type": "url", "locator": {"url": "https://a.example/y"}},
        ),
    ],
)
def test_evidence_id_distinguishes_distinct_passages(left, right):
    assert derive_evidence_id(_passage(**left)) != derive_evidence_id(_passage(**right))


def test_evidence_id_is_independent_of_locator_key_order():
    left = _passage(locator={"page_number": 1, "section": "intro"})
    right = _passage(locator={"section": "intro", "page_number": 1})
    assert derive_evidence_id(left) == derive_evidence_id(right)


@pytest.mark.parametrize(
    "bad_locator",
    [123, [1, 2], ["page_number"], "page 1", "page_number"],
)
def test_from_retrieved_passage_rejects_non_dict_locator_as_value_error(bad_locator):
    with pytest.raises(ValueError, match="Locator must be a dict or None"):
        EvidenceItem.from_retrieved_passage(_passage(locator=bad_locator))


def test_from_retrieved_passage_accepts_valid_dict_locator():
    locator = {"page_number": 2, "section": "intro"}
    item = EvidenceItem.from_retrieved_passage(_passage(locator=locator))
    assert item.locator == locator


@pytest.mark.parametrize("bad_page", [0, -1, True, False, 1.0, "1", None])
def test_rejects_invalid_page_numbers(bad_page):
    with pytest.raises(ValueError):
        EvidenceItem.from_retrieved_passage(_passage(locator={"page_number": bad_page}))


def test_pdf_without_page_number_is_allowed():
    item = _evidence(locator_type=None, locator=None)
    assert item.locator is None


def test_evidence_item_rejects_mismatched_evidence_id():
    with pytest.raises(ValidationError, match="evidence_id does not match"):
        EvidenceItem(**_evidence_kwargs(evidence_id="pdf:doc-123:p1:c0"))

    # Changing an identity field without recomputing the ID is rejected.
    with pytest.raises(ValidationError, match="evidence_id does not match"):
        EvidenceItem(**_evidence_kwargs(source_id="doc-999"))


def test_evidence_item_direct_construction_with_derived_id():
    kwargs = _evidence_kwargs()
    assert EvidenceItem(**kwargs) == _evidence()


# ---------------------------------------------------------------------------
# Evidence representation, text, and validation (F5, booleans)
# ---------------------------------------------------------------------------


def test_evidence_item_preserves_metadata_and_separates_retrieval_score():
    pdf_item = _evidence(
        text="Water boils at 100 degrees Celsius.",
        source_id="doc-water",
        chunk_index=2,
        score=0.92,
        locator={"page_number": 3},
    )
    assert pdf_item.source_type == "pdf"
    assert pdf_item.source_id == "doc-water"
    assert pdf_item.chunk_index == 2
    assert pdf_item.locator_type == "page"
    assert pdf_item.locator == {"page_number": 3}
    assert pdf_item.retrieval_score == pytest.approx(0.92)
    assert "entailment" not in EvidenceItem.model_fields
    assert "scores" not in EvidenceItem.model_fields

    web_item = _evidence(
        source_type="web",
        source_id="web-1",
        score=-0.15,
        locator_type="url",
        locator={"url": "https://example.com/water"},
    )
    assert web_item.source_type == "web"
    assert web_item.locator_type == "url"
    assert web_item.locator == {"url": "https://example.com/water"}
    assert web_item.retrieval_score == pytest.approx(-0.15)


def test_evidence_text_is_preserved_exactly():
    original = "  Water boils\tat 100 °C.\n"
    item = _evidence(text=original)
    assert item.text == original


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t "])
def test_rejects_whitespace_only_evidence_text(bad_text):
    with pytest.raises(ValueError):
        _evidence(text=bad_text)


@pytest.mark.parametrize("field", ["source_type", "source_id"])
@pytest.mark.parametrize("bad_value", ["", "   ", " doc-1", "doc-1 "])
def test_rejects_invalid_source_identifiers(field, bad_value):
    with pytest.raises(ValueError):
        _evidence(**{field: bad_value})


@pytest.mark.parametrize("bad_index", [True, False, -1, 1.0, "0"])
def test_rejects_invalid_chunk_index(bad_index):
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence_kwargs(chunk_index=bad_index))


@pytest.mark.parametrize("bad_score", [math.nan, math.inf, -math.inf, True, "0.5", None])
def test_evidence_item_rejects_invalid_retrieval_score(bad_score):
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence_kwargs(retrieval_score=bad_score))


def test_evidence_item_rejects_extra_fields():
    with pytest.raises(ValidationError):
        EvidenceItem(**_evidence_kwargs(nli_score=0.9))


# ---------------------------------------------------------------------------
# Locator JSON compatibility (F6)
# ---------------------------------------------------------------------------


def test_locator_preserves_nested_json_metadata():
    locator = {
        "page_number": 4,
        "bbox": [10.5, 20.0, 30, 40],
        "section": {"title": "Results", "path": ["2", "2.1"]},
        "ocr": False,
        "note": None,
    }
    item = _evidence(locator=locator)
    assert item.locator == locator


@pytest.mark.parametrize(
    "bad_locator",
    [
        {"tags": {"a", "b"}},
        {"span": (1, 2)},
        {"raw": b"bytes"},
        {"obj": object()},
        {"nested": {"value": math.nan}},
        {"values": [1.0, math.inf]},
        {1: "non-string key"},
    ],
)
def test_rejects_non_json_locator_values(bad_locator):
    with pytest.raises(ValueError):
        _evidence(locator_type="custom", locator=bad_locator)


@pytest.mark.parametrize(
    "bad_locator",
    [{"nested": {"value": math.nan}}, {"values": [-math.inf]}, {"span": (1, 2)}],
)
def test_direct_construction_rejects_non_json_locator_at_field_level(bad_locator):
    with pytest.raises(ValidationError, match="locator"):
        EvidenceItem(**_evidence_kwargs(locator=bad_locator))


# ---------------------------------------------------------------------------
# Mutation and aliasing (F2)
# ---------------------------------------------------------------------------


def test_evidence_item_does_not_alias_retrieved_passage_locator():
    source_locator = {"page_number": 1, "section": {"path": ["1"]}}
    passage = _passage(locator=source_locator)
    item = EvidenceItem.from_retrieved_passage(passage)

    source_locator["section"]["path"].append("mutated")
    source_locator["extra"] = True

    assert item.locator == {"page_number": 1, "section": {"path": ["1"]}}
    assert item.locator is not passage.locator
    assert item.locator["section"] is not passage.locator["section"]


def test_evidence_item_attributes_cannot_be_reassigned():
    item = _evidence()
    with pytest.raises(ValidationError):
        item.text = "Different text."
    with pytest.raises(ValidationError):
        item.locator = {}


def test_claim_result_collections_are_immutable_tuples():
    evidence = _evidence()
    result = ClaimVerificationResult(
        claim_text="The museum opened in 1924.",
        verdict=Verdict.SUPPORTED,
        evidence=[evidence],
        nli_results=[_nli_result(evidence.evidence_id)],
        reason="test_reason",
    )
    assert isinstance(result.evidence, tuple)
    assert isinstance(result.nli_results, tuple)
    with pytest.raises(AttributeError):
        result.evidence.append(evidence)  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        result.nli_results[0] = result.nli_results[0]  # type: ignore[index]
    with pytest.raises(ValidationError):
        result.evidence = ()


def test_claim_result_does_not_alias_input_list():
    evidence = _evidence()
    evidence_list = [evidence]
    nli_list = [_nli_result(evidence.evidence_id)]
    result = ClaimVerificationResult(
        claim_text="Claim.",
        verdict=Verdict.SUPPORTED,
        evidence=evidence_list,
        nli_results=nli_list,
        reason="test_reason",
    )
    evidence_list.clear()
    nli_list.clear()
    assert len(result.evidence) == 1
    assert len(result.nli_results) == 1


# ---------------------------------------------------------------------------
# Evidence/NLI association (F3)
# ---------------------------------------------------------------------------


def test_claim_result_without_evidence_or_nli_results_is_valid():
    result = ClaimVerificationResult(
        claim_text="The museum has a glass roof.",
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        reason="no_evidence_retrieved",
    )
    assert result.evidence == ()
    assert result.nli_results == ()
    assert result.has_conflicting_evidence is False


def test_claim_result_associates_nli_results_by_evidence_id_in_any_order():
    first = _evidence(chunk_index=0)
    second = _evidence(chunk_index=1, text="The museum opened in 1931.")
    contradiction = NLIScores(entailment=0.02, contradiction=0.95, neutral=0.03)
    result = ClaimVerificationResult(
        claim_text="The museum opened in 1924.",
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        evidence=[first, second],
        nli_results=[
            _nli_result(
                second.evidence_id,
                scores=contradiction,
                predicted_label=NLILabel.CONTRADICTION,
            ),
            _nli_result(first.evidence_id),
        ],
        has_conflicting_evidence=True,
        reason="conflicting_evidence",
    )
    by_id = {r.evidence_id: r for r in result.nli_results}
    assert by_id[first.evidence_id].predicted_label == NLILabel.ENTAILMENT
    assert by_id[second.evidence_id].predicted_label == NLILabel.CONTRADICTION
    assert result.has_conflicting_evidence is True


def test_claim_result_rejects_dangling_nli_reference():
    evidence = _evidence()
    with pytest.raises(ValidationError, match="unknown evidence_id"):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.SUPPORTED,
            evidence=[evidence],
            nli_results=[
                _nli_result(evidence.evidence_id),
                _nli_result("ev1_" + "0" * 64),
            ],
            reason="test_reason",
        )


def test_claim_result_rejects_nli_results_without_evidence():
    with pytest.raises(ValidationError, match="unknown evidence_id"):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.SUPPORTED,
            nli_results=[_nli_result("ev1_" + "0" * 64)],
            reason="test_reason",
        )


def test_claim_result_rejects_evidence_missing_nli_result():
    first = _evidence(chunk_index=0)
    second = _evidence(chunk_index=1)
    with pytest.raises(ValidationError, match="lack an NLI result"):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.SUPPORTED,
            evidence=[first, second],
            nli_results=[_nli_result(first.evidence_id)],
            reason="test_reason",
        )


def test_claim_result_rejects_duplicate_evidence():
    evidence = _evidence()
    with pytest.raises(ValidationError, match="duplicate evidence_id"):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.SUPPORTED,
            evidence=[evidence, evidence],
            nli_results=[_nli_result(evidence.evidence_id)],
            reason="test_reason",
        )


def test_claim_result_rejects_multiple_nli_results_for_one_evidence():
    evidence = _evidence()
    with pytest.raises(ValidationError, match="multiple results"):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.SUPPORTED,
            evidence=[evidence],
            nli_results=[
                _nli_result(evidence.evidence_id),
                _nli_result(evidence.evidence_id),
            ],
            reason="test_reason",
        )


# ---------------------------------------------------------------------------
# Claim result fields (F4, F5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_flag", [1, 0, "yes", "false", "true", None])
def test_conflict_flag_rejects_non_boolean_values(bad_flag):
    with pytest.raises(ValidationError):
        ClaimVerificationResult(
            claim_text="Claim.",
            verdict=Verdict.INSUFFICIENT_EVIDENCE,
            has_conflicting_evidence=bad_flag,
            reason="test_reason",
        )


def test_claim_text_is_preserved_exactly():
    original = " The museum opened in 1924. "
    result = ClaimVerificationResult(
        claim_text=original,
        verdict=Verdict.INSUFFICIENT_EVIDENCE,
        reason="no_evidence_retrieved",
    )
    assert result.claim_text == original


@pytest.mark.parametrize(
    "kwargs",
    [
        {"claim_text": "   ", "verdict": Verdict.SUPPORTED, "reason": "ok"},
        {"claim_text": "Claim.", "verdict": Verdict.SUPPORTED, "reason": "  "},
        {"claim_text": "Claim.", "verdict": Verdict.SUPPORTED, "reason": " ok"},
        {"claim_text": "Claim.", "verdict": Verdict.SUPPORTED},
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


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_claim_result_json_round_trip_preserves_contract():
    first = _evidence(
        text="  The museum opened in 1924.\n",
        locator={"page_number": 2, "section": {"path": ["History"]}},
    )
    second = _evidence(
        source_type="web",
        source_id="web-1",
        chunk_index=3,
        score=-0.2,
        locator_type="url",
        locator={"url": "https://example.com/museum"},
    )
    original = ClaimVerificationResult(
        claim_text="The museum opened in 1924.",
        verdict=Verdict.SUPPORTED,
        evidence=[first, second],
        nli_results=[
            _nli_result(first.evidence_id),
            _nli_result(
                second.evidence_id,
                scores=NLIScores(entailment=0.1, contradiction=0.1, neutral=0.8),
                predicted_label=NLILabel.NEUTRAL,
            ),
        ],
        has_conflicting_evidence=False,
        reason="entailed_by_evidence",
    )

    restored = ClaimVerificationResult.model_validate_json(original.model_dump_json())

    assert restored == original
    assert restored.evidence[0].text == "  The museum opened in 1924.\n"
    assert restored.evidence[0].evidence_id == first.evidence_id
    assert restored.verdict is Verdict.SUPPORTED
    assert restored.nli_results[1].predicted_label is NLILabel.NEUTRAL
    assert isinstance(restored.evidence, tuple)


def test_json_round_trip_rejects_tampered_evidence_text():
    evidence = _evidence()
    payload = evidence.model_dump()
    payload["text"] = "Tampered text."
    with pytest.raises(ValidationError, match="evidence_id does not match"):
        EvidenceItem.model_validate(payload)
