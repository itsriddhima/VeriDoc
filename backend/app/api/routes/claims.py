"""API endpoints for claim extraction."""

from fastapi import APIRouter, Depends, status

from app.schemas.claim import (
    ClaimExtractionRequest,
    ClaimExtractionResponse,
)
from app.services.claim_extraction import ClaimExtractionService


router = APIRouter(tags=["claims"])


def get_claim_extraction_service() -> ClaimExtractionService:
    """Provide a claim extraction service instance for the request."""

    return ClaimExtractionService()


@router.post(
    "/claims/extract",
    response_model=ClaimExtractionResponse,
    status_code=status.HTTP_200_OK,
    description=(
        "Extract sentence-level claim candidates from an AI-generated response. "
        "Returned items are sentence-level candidates, not confirmed factual claims."
    ),
)
def extract_claims(
    payload: ClaimExtractionRequest,
    claim_service: ClaimExtractionService = Depends(get_claim_extraction_service),
) -> ClaimExtractionResponse:
    """Extract sentence-level claim candidates from the submitted response."""

    return claim_service.extract(payload.response_text)
