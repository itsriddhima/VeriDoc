
"""Local filesystem storage for uploaded documents."""

import os
import tempfile
from pathlib import Path
from uuid import UUID


class FileStorageError(Exception):
    """Raised when a storage operation fails."""


class DocumentNotFoundError(Exception):
    """Raised when a requested document does not exist."""


class LocalFileStorage:
    """Stores and manages PDFs using generated document identifiers."""

    def __init__(self, upload_dir: Path):
        self.upload_dir = upload_dir

    def _get_document_path(self, document_id: str) -> Path:
        """Build a safe storage path from a validated UUID."""

        try:
            validated_id = UUID(document_id)
        except (ValueError, TypeError, AttributeError) as exc:
            raise DocumentNotFoundError(
                "The requested document was not found."
            ) from exc

        return self.upload_dir / f"{validated_id}.pdf"

    def save(self, document_id: str, content: bytes) -> Path:
        """Save a PDF atomically and return its storage path."""

        destination = self._get_document_path(document_id)
        temporary_path = None

        try:
            self.upload_dir.mkdir(parents=True, exist_ok=True)

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.upload_dir,
                prefix=f".{destination.stem}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                temporary_file.write(content)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            os.replace(temporary_path, destination)

            return destination

        except OSError as exc:
            raise FileStorageError(
                "The uploaded document could not be stored."
            ) from exc

        finally:
            if temporary_path is not None and temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError as exc:
                    raise FileStorageError(
                        "Temporary document cleanup failed."
                    ) from exc

    def get_path(self, document_id: str) -> Path:
        """Return the path of an existing document."""

        path = self._get_document_path(document_id)

        try:
            if not path.is_file():
                raise DocumentNotFoundError(
                    "The requested document was not found."
                )

        except FileNotFoundError as exc:
            raise DocumentNotFoundError(
                "The requested document was not found."
            ) from exc

        except OSError as exc:
            raise FileStorageError(
                "The document could not be accessed."
            ) from exc

        return path

    def delete(self, document_id: str) -> None:
        """Delete an existing document."""

        path = self._get_document_path(document_id)

        try:
            path.unlink()

        except FileNotFoundError as exc:
            raise DocumentNotFoundError(
                "The requested document was not found."
            ) from exc

        except OSError as exc:
            raise FileStorageError(
                "The document could not be deleted."
            ) from exc
