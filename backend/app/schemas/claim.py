"""Schemas for AI response claim extraction."""

from pydantic import BaseModel, Field


class ClaimExtractionRequest(BaseModel):
    """AI-generated response submitted for claim extraction."""

    response_text: str = Field(
        min_length=1,
        max_length=100_000,
        description="The original AI-generated response.",
    )


class ExtractedClaim(BaseModel):
    """A factual claim candidate with its original position."""

    text: str = Field(min_length=1)
    claim_index: int = Field(ge=0)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class ClaimExtractionResponse(BaseModel):
    """Claims extracted from an AI-generated response."""

    claims: list[ExtractedClaim]
    total_claims: int = Field(ge=0)
