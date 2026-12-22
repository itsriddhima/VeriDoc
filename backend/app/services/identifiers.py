"""Canonical identifier helpers shared by upload, retrieval and verification.

Documents are stored with ``str(uuid4())`` identifiers (lower-case, hyphenated).
Callers may legitimately present the same UUID as upper-case, brace-wrapped,
``urn:uuid:`` prefixed or un-hyphenated text. Qdrant payload filters use exact
string matching, so any non-canonical spelling silently matched *nothing* and
produced an empty (and misleading) retrieval result. Every boundary that
accepts a document identifier must therefore canonicalise it first.
"""

from __future__ import annotations

from uuid import UUID


def canonical_uuid(value: object) -> str:
    """Return the canonical lower-case hyphenated form of a UUID.

    Raises ``ValueError`` for anything that is not a valid UUID string.
    """
    if isinstance(value, UUID):
        return str(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("identifier must be a non-empty UUID string.")
    try:
        return str(UUID(value.strip()))
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError("identifier is not a valid UUID.") from exc


def canonical_uuid_or_none(value: object) -> str | None:
    """Return the canonical UUID text, or ``None`` when ``value`` is not a UUID."""
    try:
        return canonical_uuid(value)
    except ValueError:
        return None
