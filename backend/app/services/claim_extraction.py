"""Service for extracting sentence candidates from AI responses."""

from app.schemas.claim import (
    ClaimExtractionResponse,
    ExtractedClaim,
)
from app.services.text_preprocessor import split_sentences


class ClaimExtractionService:
    """Extract sentence candidates while preserving original positions."""

    def extract(self, response_text: str) -> ClaimExtractionResponse:
        """Convert response sentences into indexed claim candidates."""

        sentences = split_sentences(response_text)

        claims = [
            ExtractedClaim(
                text=sentence.text,
                claim_index=index,
                start_char=sentence.start_char,
                end_char=sentence.end_char,
            )
            for index, sentence in enumerate(sentences)
        ]

        return ClaimExtractionResponse(
            claims=claims,
            total_claims=len(claims),
        )
