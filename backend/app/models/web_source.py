"""ORM models for web-based evidence sources and extracted web pages."""

from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any
import uuid

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base

if TYPE_CHECKING:
    from app.models.extraction import RunDocument


def _utc_now() -> datetime:
    """Return the current UTC-aware timestamp."""

    return datetime.now(timezone.utc)


class WebSource(Base):
    """Metadata for a user-provided website or URL evidence source."""

    __tablename__ = "web_sources"
    __table_args__ = (
        CheckConstraint(
            "length(trim(original_url)) > 0",
            name="ck_web_sources_original_url_non_empty",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    original_url: Mapped[str] = mapped_column(String(2048), nullable=False, index=True)
    canonical_url: Mapped[str | None] = mapped_column(
        String(2048),
        nullable=True,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    status: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    extraction_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )

    pages: Mapped[list["WebPage"]] = relationship(
        back_populates="web_source",
        cascade="all, delete-orphan",
        order_by="WebPage.fetched_at",
    )
    run_documents: Mapped[list["RunDocument"]] = relationship(
        back_populates="web_source",
    )


class WebPage(Base):
    """Extracted text content and metadata for a single page of a WebSource."""

    __tablename__ = "web_pages"
    __table_args__ = (
        UniqueConstraint(
            "web_source_id",
            "url",
            name="uq_web_pages_web_source_id_url",
        ),
        CheckConstraint(
            "length(trim(url)) > 0",
            name="ck_web_pages_url_non_empty",
        ),
        CheckConstraint(
            "http_status IS NULL OR (http_status >= 100 AND http_status <= 599)",
            name="ck_web_pages_http_status_valid",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        primary_key=True,
        default=uuid.uuid4,
    )
    web_source_id: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        ForeignKey("web_sources.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    url: Mapped[str] = mapped_column(String(2048), nullable=False)
    canonical_url: Mapped[str | None] = mapped_column(
        String(2048),
        nullable=True,
        index=True,
    )
    title: Mapped[str | None] = mapped_column(String(512), nullable=True)
    extracted_text: Mapped[str] = mapped_column(Text, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=_utc_now,
    )
    http_status: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(
        String(64),
        nullable=True,
        index=True,
    )
    extraction_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True,
    )

    web_source: Mapped["WebSource"] = relationship(back_populates="pages")
