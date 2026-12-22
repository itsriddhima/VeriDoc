"""Persistence helper for claim extraction runs."""

from collections.abc import Sequence

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.models import Claim, ExtractionRun
from app.schemas.claim import ExtractedClaim


class ClaimPersistenceError(Exception):
    """Raised when an extraction run and its claims cannot be persisted."""


def persist_claim_extraction(
    db: Session,
    response_text: str,
    claims: Sequence[ExtractedClaim],
) -> None:
    """Persist an extraction run and all its claims in one transaction."""

    try:
        run = ExtractionRun(
            response_text=response_text,
            status="completed",
            claims=[
                Claim(
                    text=claim.text,
                    claim_index=claim.claim_index,
                    start_char=claim.start_char,
                    end_char=claim.end_char,
                )
                for claim in claims
            ],
        )
        db.add(run)
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        raise ClaimPersistenceError(
            "Failed to persist the claim extraction."
        ) from exc
    except Exception as exc:
        db.rollback()
        raise ClaimPersistenceError(
            "Failed to persist the claim extraction."
        ) from exc
