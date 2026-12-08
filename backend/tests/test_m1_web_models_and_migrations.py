"""Focused M1 tests for WebSource, WebPage, RunDocument extensions, and Alembic migrations."""

from pathlib import Path
import uuid

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from app.core.database import Base, create_db_engine, create_session_factory
from app.models import (
    Document,
    ExtractionRun,
    RunDocument,
    WebPage,
    WebSource,
)


@pytest.fixture()
def db_session(tmp_path):
    """Provide an isolated SQLite database session with all ORM tables."""

    db_path = tmp_path / "web_models.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    session = create_session_factory(engine)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_web_source_and_web_page_persistence(db_session):
    """WebSource and WebPage records persist with proper parent-child relationships."""

    source = WebSource(
        original_url="https://example.com/docs",
        canonical_url="https://example.com/docs/",
        title="Example Docs",
        status="pending",
        extraction_metadata={"crawler_depth": 1},
    )
    source.pages.append(
        WebPage(
            url="https://example.com/docs/intro",
            canonical_url="https://example.com/docs/intro",
            title="Intro",
            extracted_text="Welcome to Example Docs.",
            http_status=200,
            content_hash="a" * 64,
            extraction_metadata={"extractor": "trafilatura"},
        )
    )
    db_session.add(source)
    db_session.commit()
    db_session.expire_all()

    loaded = db_session.get(WebSource, source.id)
    assert loaded is not None
    assert isinstance(loaded.id, uuid.UUID)
    assert loaded.created_at is not None
    assert loaded.title == "Example Docs"
    assert len(loaded.pages) == 1
    assert loaded.pages[0].web_source_id == loaded.id
    assert loaded.pages[0].http_status == 200
    assert loaded.pages[0].content_hash == "a" * 64


def test_web_page_constraints_and_uniqueness(db_session):
    """WebPage enforces FK, uniqueness within source, non-empty URL, and HTTP status bounds."""

    orphan = WebPage(
        web_source_id=uuid.uuid4(),
        url="https://example.com/orphan",
        extracted_text="Orphan",
    )
    db_session.add(orphan)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    source = WebSource(original_url="https://example.com", status="pending")
    db_session.add(source)
    db_session.flush()

    db_session.add(
        WebPage(
            web_source_id=source.id,
            url="https://example.com/page1",
            extracted_text="First",
            http_status=200,
        )
    )
    db_session.commit()

    # Duplicate URL within same WebSource
    db_session.add(
        WebPage(
            web_source_id=source.id,
            url="https://example.com/page1",
            extracted_text="Duplicate",
            http_status=200,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Invalid HTTP status
    db_session.add(
        WebPage(
            web_source_id=source.id,
            url="https://example.com/page2",
            extracted_text="Bad status",
            http_status=99,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Empty URL
    db_session.add(
        WebPage(
            web_source_id=source.id,
            url="   ",
            extracted_text="Empty URL",
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_run_document_supports_documents_and_web_sources(db_session):
    """RunDocument links an ExtractionRun to both PDF Documents and WebSources safely."""

    doc = Document(
        filename="evidence.pdf",
        file_path="/uploads/evidence.pdf",
        content_type="application/pdf",
        page_count=1,
        status="completed",
    )
    web = WebSource(original_url="https://example.com/fact", status="completed")
    run = ExtractionRun(response_text="Claim text.", status="completed")
    db_session.add_all([doc, web, run])
    db_session.flush()

    db_session.add_all(
        [
            RunDocument(run_id=run.id, document_id=doc.id),
            RunDocument(run_id=run.id, web_source_id=web.id),
        ]
    )
    db_session.commit()
    db_session.expire_all()

    loaded_run = db_session.get(ExtractionRun, run.id)
    assert len(loaded_run.run_documents) == 2
    assert {rd.document_id for rd in loaded_run.run_documents if rd.document_id} == {doc.id}
    assert {rd.web_source_id for rd in loaded_run.run_documents if rd.web_source_id} == {web.id}

    # Neither document_id nor web_source_id -> rejected
    db_session.add(RunDocument(run_id=run.id))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Both document_id and web_source_id -> rejected
    db_session.add(RunDocument(run_id=run.id, document_id=doc.id, web_source_id=web.id))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    # Duplicate web_source_id for same run -> rejected
    db_session.add(RunDocument(run_id=run.id, web_source_id=web.id))
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_alembic_upgrade_downgrade_and_data_preservation(tmp_path):
    """Alembic upgrade/downgrade/re-upgrade succeeds and preserves pre-existing RunDocument rows."""

    repo_root = Path(__file__).resolve().parents[2]
    db_path = tmp_path / "alembic_m1.db"
    alembic_cfg = Config(str(repo_root / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(repo_root / "alembic"))
    alembic_cfg.set_main_option("sqlalchemy.url", f"sqlite:///{db_path.as_posix()}")

    # 1. Upgrade to initial revision and seed a RunDocument row
    command.upgrade(alembic_cfg, "26750b349ac2")

    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    doc_id = uuid.uuid4().hex
    run_id = uuid.uuid4().hex
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO documents (id, filename, file_path, content_type, page_count, status, created_at) "
                "VALUES (:id, 'old.pdf', '/uploads/old.pdf', 'application/pdf', 1, 'completed', '2026-12-06 00:00:00')"
            ),
            {"id": doc_id},
        )
        conn.execute(
            text(
                "INSERT INTO extraction_runs (id, response_text, status, created_at) "
                "VALUES (:id, 'Old claim.', 'completed', '2026-12-06 00:00:00')"
            ),
            {"id": run_id},
        )
        conn.execute(
            text("INSERT INTO run_documents (run_id, document_id) VALUES (:run_id, :doc_id)"),
            {"run_id": run_id, "doc_id": doc_id},
        )
    engine.dispose()

    # 2. Upgrade to head and verify new tables + preserved RunDocument row
    command.upgrade(alembic_cfg, "head")
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    inspector = inspect(engine)
    assert {"web_sources", "web_pages", "run_documents"}.issubset(inspector.get_table_names())
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT id, run_id, document_id, web_source_id FROM run_documents")
        ).fetchall()
        assert len(rows) == 1
        assert rows[0].id is not None
        assert rows[0].run_id == run_id
        assert rows[0].document_id == doc_id
        assert rows[0].web_source_id is None
    engine.dispose()

    # 3. Downgrade to initial revision and re-upgrade to head
    command.downgrade(alembic_cfg, "26750b349ac2")
    command.upgrade(alembic_cfg, "head")
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT run_id, document_id FROM run_documents")).fetchall()
        assert len(rows) == 1
        assert rows[0].run_id == run_id
        assert rows[0].document_id == doc_id
    engine.dispose()
