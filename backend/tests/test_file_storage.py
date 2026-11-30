
"""Failure-path tests for local document storage."""

from pathlib import Path
from uuid import uuid4

import pytest

from app.services.file_storage import (
    FileStorageError,
    LocalFileStorage,
)


def test_failed_save_cleans_up_temporary_file(tmp_path, monkeypatch):
    storage = LocalFileStorage(tmp_path)
    document_id = str(uuid4())

    def fail_replace(source, destination):
        raise OSError("Simulated disk failure")

    monkeypatch.setattr(
        "app.services.file_storage.os.replace",
        fail_replace,
    )

    with pytest.raises(FileStorageError):
        storage.save(document_id, b"sample PDF content")

    assert list(tmp_path.glob("*.tmp")) == []


def test_delete_reports_filesystem_failure(tmp_path, monkeypatch):
    storage = LocalFileStorage(tmp_path)
    document_id = str(uuid4())

    document_path = storage.save(document_id, b"sample PDF content")
    original_unlink = Path.unlink

    def fail_target_unlink(path, *args, **kwargs):
        if path == document_path:
            raise PermissionError("Simulated permission failure")

        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_target_unlink)

    with pytest.raises(FileStorageError):
        storage.delete(document_id)

    assert document_path.exists()


def test_get_path_distinguishes_access_error_from_missing_file(
    tmp_path,
    monkeypatch,
):
    storage = LocalFileStorage(tmp_path)
    document_id = str(uuid4())

    document_path = tmp_path / f"{document_id}.pdf"

    def fail_is_file(path):
        if path == document_path:
            raise PermissionError("Simulated access failure")

        return False

    monkeypatch.setattr(Path, "is_file", fail_is_file)

    with pytest.raises(FileStorageError):
        storage.get_path(document_id)
