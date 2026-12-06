"""Database engine, session factory, declarative base, and session dependency."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _is_sqlite_url(database_url: str) -> bool:
    """Return True when the configured database URL targets SQLite."""

    return make_url(database_url).get_backend_name() == "sqlite"


def ensure_sqlite_directory(database_url: str) -> None:
    """Ensure the parent directory for a file-backed SQLite database exists."""

    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        return

    database_path = url.database
    if not database_path or database_path == ":memory:":
        return

    Path(database_path).parent.mkdir(parents=True, exist_ok=True)


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy engine for the given database URL."""

    ensure_sqlite_directory(database_url)

    connect_args: dict[str, object] = {}
    if _is_sqlite_url(database_url):
        connect_args["check_same_thread"] = False

    db_engine = create_engine(database_url, connect_args=connect_args)

    if _is_sqlite_url(database_url):
        @event.listens_for(db_engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return db_engine


def create_session_factory(db_engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to the provided engine."""

    return sessionmaker(
        bind=db_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )


engine = create_db_engine(settings.database_url)
SessionLocal = create_session_factory(engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a request-scoped database session and close it after use."""

    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
