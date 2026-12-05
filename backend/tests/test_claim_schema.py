import pytest
from pydantic import ValidationError

from app.schemas.claim import (
    ClaimExtractionRequest,
    ClaimExtractionResponse,
    ExtractedClaim,
)


def test_valid_extraction_request():
    request = ClaimExtractionRequest(
        response_text="India became independent in 1947."
    )

    assert request.response_text == "India became independent in 1947."


def test_rejects_empty_response():
    with pytest.raises(ValidationError):
        ClaimExtractionRequest(response_text="")


def test_rejects_response_over_limit():
    with pytest.raises(ValidationError):
        ClaimExtractionRequest(response_text="a" * 100_001)


def test_valid_extracted_claim():
    claim = ExtractedClaim(
        text="India became independent in 1947.",
        claim_index=0,
        start_char=0,
        end_char=35,
    )

    assert claim.claim_index == 0
    assert claim.end_char > claim.start_char


def test_rejects_negative_claim_index():
    with pytest.raises(ValidationError):
        ExtractedClaim(
            text="India became independent in 1947.",
            claim_index=-1,
            start_char=0,
            end_char=35,
        )


def test_valid_extraction_response():
    claim = ExtractedClaim(
        text="India became independent in 1947.",
        claim_index=0,
        start_char=0,
        end_char=35,
    )

    response = ClaimExtractionResponse(
        claims=[claim],
        total_claims=1,
    )

    assert response.total_claims == len(response.claims)
