"""ORM models for extraction runs, run-document links, and claim candidates."""

from datetime import datetime, timezone
from typing import TYPE_CHECKING
import uuid

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

if TYPE_CHECKING:
    from app.models.document import Document


def _utc_now() -> datetime:
    """Return the current UTC-aware timestamp."""

    return datetime.now(timezone.utc)


class ExtractionRun(Base):
    """Record of an AI response claim-extraction run."""

    __tablename__ = "extraction_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

    run_documents: Mapped[list["RunDocument"]] = relationship(
        back_populates="run",
    )
    claims: Mapped[list["Claim"]] = relationship(
        back_populates="run",
        order_by="Claim.claim_index",
    )


class RunDocument(Base):
    """Association object linking an extraction run to a source document."""

    __tablename__ = "run_documents"

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"),
        primary_key=True,
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("documents.id", ondelete="RESTRICT"),
        primary_key=True,
        index=True,
    )

    run: Mapped["ExtractionRun"] = relationship(back_populates="run_documents")
    document: Mapped["Document"] = relationship(back_populates="run_documents")


class Claim(Base):
    """Sentence-level claim candidate extracted during an extraction run."""

    __tablename__ = "claims"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "claim_index",
            name="uq_claims_run_id_claim_index",
        ),
        CheckConstraint(
            "claim_index >= 0",
            name="ck_claims_claim_index_non_negative",
        ),
        CheckConstraint(
            "start_char >= 0",
            name="ck_claims_start_char_non_negative",
        ),
        CheckConstraint(
            "end_char >= start_char",
            name="ck_claims_end_char_gte_start_char",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("extraction_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    claim_index: Mapped[int] = mapped_column(Integer, nullable=False)
    start_char: Mapped[int] = mapped_column(Integer, nullable=False)
    end_char: Mapped[int] = mapped_column(Integer, nullable=False)

    run: Mapped["ExtractionRun"] = relationship(back_populates="claims")
