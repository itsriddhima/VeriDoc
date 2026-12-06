"""Integration tests for claim extraction API."""

from fastapi.testclient import TestClient

from app.api.routes.claims import get_claim_extraction_service
from app.main import app
from app.schemas.claim import ClaimExtractionResponse, ExtractedClaim


client = TestClient(app)


def test_extract_claims_multiple_sentences():
    """POST /api/v1/claims/extract returns ordered sentences with exact offsets."""

    text = "The sky is blue. Water boils at 100 degrees Celsius."
    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": text},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total_claims"] == 2
    assert len(data["claims"]) == 2

    first, second = data["claims"]
    assert first == {
        "text": "The sky is blue.",
        "claim_index": 0,
        "start_char": 0,
        "end_char": 16,
    }
    assert text[first["start_char"] : first["end_char"]] == first["text"]

    assert second == {
        "text": "Water boils at 100 degrees Celsius.",
        "claim_index": 1,
        "start_char": 17,
        "end_char": 52,
    }
    assert text[second["start_char"] : second["end_char"]] == second["text"]


def test_extract_claims_empty_text_returns_422():
    """Empty response_text should be rejected with HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": ""},
    )

    assert response.status_code == 422


def test_extract_claims_missing_field_returns_422():
    """Missing response_text should be rejected with HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={},
    )

    assert response.status_code == 422


def test_extract_claims_oversized_text_returns_422():
    """response_text exceeding 100,000 characters should return HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": "a" * 100_001},
    )

    assert response.status_code == 422


def test_extract_claims_delegates_to_injected_service():
    """Endpoint should delegate extraction to the injected ClaimExtractionService."""

    captured: list[str] = []

    class StubClaimExtractionService:
        def extract(self, response_text: str) -> ClaimExtractionResponse:
            captured.append(response_text)
            return ClaimExtractionResponse(
                claims=[
                    ExtractedClaim(
                        text="Stubbed claim.",
                        claim_index=0,
                        start_char=0,
                        end_char=14,
                    )
                ],
                total_claims=1,
            )

    app.dependency_overrides[get_claim_extraction_service] = (
        lambda: StubClaimExtractionService()
    )
    try:
        response = client.post(
            "/api/v1/claims/extract",
            json={"response_text": "Input text."},
        )
    finally:
        app.dependency_overrides.pop(get_claim_extraction_service, None)

    assert response.status_code == 200
    assert captured == ["Input text."]
    assert response.json() == {
        "claims": [
            {
                "text": "Stubbed claim.",
                "claim_index": 0,
                "start_char": 0,
                "end_char": 14,
            }
        ],
        "total_claims": 1,
    }
