from app.services.claim_extraction import ClaimExtractionService


def test_extracts_multiple_sentences():
    service = ClaimExtractionService()

    result = service.extract(
        "India became independent in 1947. Delhi is its capital."
    )

    assert result.total_claims == 2
    assert [claim.text for claim in result.claims] == [
        "India became independent in 1947.",
        "Delhi is its capital.",
    ]


def test_preserves_original_offsets():
    service = ClaimExtractionService()
    response_text = "First sentence.  Second sentence."

    result = service.extract(response_text)

    for claim in result.claims:
        assert response_text[claim.start_char:claim.end_char] == claim.text


def test_preserves_compound_sentences():
    service = ClaimExtractionService()
    response_text = (
        "India became independent in 1947 "
        "and adopted its constitution in 1950."
    )

    result = service.extract(response_text)

    assert result.total_claims == 1
    assert result.claims[0].text == response_text


def test_handles_empty_whitespace_response():
    service = ClaimExtractionService()

    result = service.extract("   ")

    assert result.total_claims == 0
    assert result.claims == []


def test_claim_indexes_are_sequential():
    service = ClaimExtractionService()

    result = service.extract("First. Second. Third.")

    assert [claim.claim_index for claim in result.claims] == [0, 1, 2]
