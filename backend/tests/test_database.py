"""Tests for database engine, session factory, configuration, and lifecycle."""

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core import database
from app.core.config import Settings, settings


def test_engine_connectivity_and_directory_creation(tmp_path):
    """Engine creation should create nested SQLite directories and connect."""

    db_path = tmp_path / "nested" / "test_veridoc.db"
    db_url = f"sqlite:///{db_path.as_posix()}"

    test_engine = database.create_db_engine(db_url)
    try:
        assert db_path.parent.exists()

        with test_engine.connect() as connection:
            result = connection.execute(text("SELECT 1")).scalar_one()
            assert result == 1
    finally:
        test_engine.dispose()


def test_session_factory_creates_usable_session(tmp_path):
    """Session factory should create a working SQLAlchemy 2.x Session."""

    db_path = tmp_path / "session_test.db"
    test_engine = database.create_db_engine(f"sqlite:///{db_path.as_posix()}")
    session_factory = database.create_session_factory(test_engine)

    try:
        with session_factory() as session:
            assert isinstance(session, Session)
            assert session.execute(text("SELECT 42")).scalar_one() == 42
    finally:
        test_engine.dispose()


def test_get_db_yields_usable_session_and_closes_on_exit(tmp_path, monkeypatch):
    """get_db should yield an active session and close it after generator exit."""

    db_path = tmp_path / "dependency_test.db"
    test_engine = database.create_db_engine(f"sqlite:///{db_path.as_posix()}")
    test_session_factory = database.create_session_factory(test_engine)

    closed = False

    def tracked_factory() -> Session:
        session = test_session_factory()
        original_close = session.close

        def tracked_close() -> None:
            nonlocal closed
            closed = True
            original_close()

        monkeypatch.setattr(session, "close", tracked_close)
        return session

    monkeypatch.setattr(database, "SessionLocal", tracked_factory)

    try:
        generator = database.get_db()
        session = next(generator)
        assert isinstance(session, Session)
        assert session.execute(text("SELECT 1")).scalar_one() == 1
        assert closed is False

        with pytest.raises(StopIteration):
            next(generator)

        assert closed is True
    finally:
        test_engine.dispose()


def test_get_db_closes_session_on_exception(tmp_path, monkeypatch):
    """get_db should still close the session when consumer code raises."""

    db_path = tmp_path / "dependency_error_test.db"
    test_engine = database.create_db_engine(f"sqlite:///{db_path.as_posix()}")
    test_session_factory = database.create_session_factory(test_engine)

    closed = False

    def tracked_factory() -> Session:
        session = test_session_factory()
        original_close = session.close

        def tracked_close() -> None:
            nonlocal closed
            closed = True
            original_close()

        monkeypatch.setattr(session, "close", tracked_close)
        return session

    monkeypatch.setattr(database, "SessionLocal", tracked_factory)

    try:
        generator = database.get_db()
        next(generator)

        with pytest.raises(RuntimeError, match="simulated failure"):
            generator.throw(RuntimeError("simulated failure"))

        assert closed is True
    finally:
        test_engine.dispose()


def test_settings_supports_test_database_url(tmp_path, monkeypatch):
    """Settings should accept VERIDOC_DATABASE_URL without altering default settings."""

    test_db_path = tmp_path / "override.db"
    override_url = f"sqlite:///{test_db_path.as_posix()}"

    monkeypatch.setenv("VERIDOC_DATABASE_URL", override_url)
    test_settings = Settings()

    assert test_settings.database_url == override_url
    assert settings.database_url != override_url
    assert settings.database_url.endswith("/data/veridoc.db")
