"""API endpoints for claim extraction."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.claim import (
    ClaimExtractionRequest,
    ClaimExtractionResponse,
)
from app.services.claim_extraction import ClaimExtractionService
from app.services.claim_persistence import (
    ClaimPersistenceError,
    persist_claim_extraction,
)


router = APIRouter(tags=["claims"])


def get_claim_extraction_service() -> ClaimExtractionService:
    """Provide a claim extraction service instance for the request."""

    return ClaimExtractionService()


@router.post(
    "/claims/extract",
    response_model=ClaimExtractionResponse,
    status_code=status.HTTP_200_OK,
    description=(
        "Extract and persist atomic claim candidates from an AI-generated response. "
        "Returned items are candidates, not confirmed factual claims."
    ),
)
def extract_claims(
    payload: ClaimExtractionRequest,
    db: Session = Depends(get_db),
    claim_service: ClaimExtractionService = Depends(get_claim_extraction_service),
) -> ClaimExtractionResponse:
    """Extract and persist atomic claim candidates from the submitted response."""

    result = claim_service.extract(payload.response_text)
    try:
        persist_claim_extraction(db, payload.response_text, result.claims)
    except ClaimPersistenceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The claim extraction could not be persisted.",
        ) from exc

    return result
