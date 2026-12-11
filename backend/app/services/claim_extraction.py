"""Service for extracting sentence candidates from AI responses."""

from app.schemas.claim import (
    ClaimExtractionResponse,
    ExtractedClaim,
)
from app.services.claim_decomposer import decompose_sentence
from app.services.text_preprocessor import split_sentences


class ClaimExtractionService:
    """Extract atomic claim candidates while preserving source positions."""

    def extract(self, response_text: str) -> ClaimExtractionResponse:
        """Convert response sentences into ordered atomic claim candidates."""

        sentences = split_sentences(response_text)
        claims: list[ExtractedClaim] = []
        for sentence in sentences:
            for claim_text in decompose_sentence(sentence.text):
                claims.append(
                    ExtractedClaim(
                        text=claim_text,
                        claim_index=len(claims),
                        start_char=sentence.start_char,
                        end_char=sentence.end_char,
                    )
                )

        return ClaimExtractionResponse(
            claims=claims,
            total_claims=len(claims),
        )
