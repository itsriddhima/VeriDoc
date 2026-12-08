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
    from app.models.web_source import WebSource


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
    """Association object linking an extraction run to a PDF document or web source."""

    __tablename__ = "run_documents"
    __table_args__ = (
        UniqueConstraint(
            "run_id",
            "document_id",
            name="uq_run_documents_run_id_document_id",
        ),
        UniqueConstraint(
            "run_id",
            "web_source_id",
            name="uq_run_documents_run_id_web_source_id",
        ),
        CheckConstraint(
            "(document_id IS NOT NULL AND web_source_id IS NULL) OR "
            "(document_id IS NULL AND web_source_id IS NOT NULL)",
            name="ck_run_documents_exactly_one_source",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("extraction_runs.id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("documents.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )
    web_source_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid,
        ForeignKey("web_sources.id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
    )

    run: Mapped["ExtractionRun"] = relationship(back_populates="run_documents")
    document: Mapped["Document | None"] = relationship(back_populates="run_documents")
    web_source: Mapped["WebSource | None"] = relationship(back_populates="run_documents")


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
