"""Tests for ORM models, relationships, constraints, and soft-deletion behavior."""

import uuid

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.core.database import Base, create_db_engine, create_session_factory
from app.models import Claim, Document, DocumentPage, ExtractionRun, RunDocument


@pytest.fixture()
def db_session(tmp_path):
    """Provide an isolated SQLite database session with all model tables created."""

    db_path = tmp_path / "models_test.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)

    session = session_factory()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def test_models_registered_with_base_metadata():
    """All five ORM tables should be registered on Base.metadata."""

    expected_tables = {
        "documents",
        "document_pages",
        "extraction_runs",
        "run_documents",
        "claims",
    }
    assert expected_tables.issubset(Base.metadata.tables.keys())


def test_uuid_generation_and_relationships(db_session):
    """Models should auto-generate UUIDs and support one-to-many relationships."""

    document = Document(
        filename="report.pdf",
        file_path="/uploads/report.pdf",
        content_type="application/pdf",
        page_count=2,
        status="processed",
    )
    document.pages.extend(
        [
            DocumentPage(
                page_number=2,
                extracted_text="Second page text.",
                character_count=17,
            ),
            DocumentPage(
                page_number=1,
                extracted_text="First page text.",
                character_count=16,
            ),
        ]
    )

    run = ExtractionRun(
        response_text="The sky is blue. Water boils at 100C.",
        status="completed",
    )
    run.claims.extend(
        [
            Claim(
                text="Water boils at 100C.",
                claim_index=1,
                start_char=17,
                end_char=37,
            ),
            Claim(
                text="The sky is blue.",
                claim_index=0,
                start_char=0,
                end_char=16,
            ),
        ]
    )

    db_session.add_all([document, run])
    db_session.commit()
    db_session.expire_all()

    loaded_doc = db_session.get(Document, document.id)
    assert isinstance(loaded_doc.id, uuid.UUID)
    assert loaded_doc.created_at is not None
    assert [page.page_number for page in loaded_doc.pages] == [1, 2]
    assert all(isinstance(page.id, uuid.UUID) for page in loaded_doc.pages)

    loaded_run = db_session.get(ExtractionRun, run.id)
    assert isinstance(loaded_run.id, uuid.UUID)
    assert loaded_run.created_at is not None
    assert [claim.claim_index for claim in loaded_run.claims] == [0, 1]
    assert loaded_run.claims[0].text == "The sky is blue."
    assert loaded_run.claims[0].start_char == 0
    assert loaded_run.claims[0].end_char == 16


def test_run_document_many_to_many_association(db_session):
    """RunDocument should link multiple documents and extraction runs."""

    doc1 = Document(
        filename="a.pdf",
        file_path="/uploads/a.pdf",
        content_type="application/pdf",
        page_count=1,
        status="processed",
    )
    doc2 = Document(
        filename="b.pdf",
        file_path="/uploads/b.pdf",
        content_type="application/pdf",
        page_count=1,
        status="processed",
    )
    run1 = ExtractionRun(response_text="Claim A.", status="completed")
    run2 = ExtractionRun(response_text="Claim B.", status="completed")

    db_session.add_all([doc1, doc2, run1, run2])
    db_session.flush()

    db_session.add_all(
        [
            RunDocument(run_id=run1.id, document_id=doc1.id),
            RunDocument(run_id=run1.id, document_id=doc2.id),
            RunDocument(run_id=run2.id, document_id=doc1.id),
        ]
    )
    db_session.commit()
    db_session.expire_all()

    loaded_run1 = db_session.get(ExtractionRun, run1.id)
    loaded_doc1 = db_session.get(Document, doc1.id)

    assert {link.document_id for link in loaded_run1.run_documents} == {doc1.id, doc2.id}
    assert {link.run_id for link in loaded_doc1.run_documents} == {run1.id, run2.id}


def test_unique_constraints(db_session):
    """Duplicate (document_id, page_number) and (run_id, claim_index) should fail."""

    document = Document(
        filename="dup.pdf",
        file_path=None,
        content_type="application/pdf",
        page_count=1,
        status="processed",
    )
    run = ExtractionRun(response_text="One. Two.", status="completed")
    db_session.add_all([document, run])
    db_session.flush()

    db_session.add(
        DocumentPage(
            document_id=document.id,
            page_number=1,
            extracted_text="Page 1",
            character_count=6,
        )
    )
    db_session.commit()

    db_session.add(
        DocumentPage(
            document_id=document.id,
            page_number=1,
            extracted_text="Duplicate Page 1",
            character_count=16,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    db_session.add(
        Claim(
            run_id=run.id,
            text="One.",
            claim_index=0,
            start_char=0,
            end_char=4,
        )
    )
    db_session.commit()

    db_session.add(
        Claim(
            run_id=run.id,
            text="Two.",
            claim_index=0,
            start_char=5,
            end_char=9,
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


@pytest.mark.parametrize(
    "factory",
    [
        lambda doc, run: Document(
            filename="bad.pdf",
            file_path=None,
            content_type="application/pdf",
            page_count=-1,
            status="failed",
        ),
        lambda doc, run: DocumentPage(
            document_id=doc.id,
            page_number=0,
            extracted_text="Zero page",
            character_count=9,
        ),
        lambda doc, run: DocumentPage(
            document_id=doc.id,
            page_number=1,
            extracted_text="Negative chars",
            character_count=-5,
        ),
        lambda doc, run: Claim(
            run_id=run.id,
            text="Bad index",
            claim_index=-1,
            start_char=0,
            end_char=9,
        ),
        lambda doc, run: Claim(
            run_id=run.id,
            text="Negative start",
            claim_index=0,
            start_char=-1,
            end_char=5,
        ),
        lambda doc, run: Claim(
            run_id=run.id,
            text="Reversed offsets",
            claim_index=0,
            start_char=10,
            end_char=5,
        ),
    ],
)
def test_check_constraints(db_session, factory):
    """Check constraints should reject invalid counts, page numbers, and offsets."""

    document = Document(
        filename="valid.pdf",
        file_path=None,
        content_type="application/pdf",
        page_count=1,
        status="processed",
    )
    run = ExtractionRun(response_text="Valid text.", status="completed")
    db_session.add_all([document, run])
    db_session.commit()

    invalid_record = factory(document, run)
    db_session.add(invalid_record)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_sqlite_foreign_key_enforcement(db_session):
    """SQLite PRAGMA foreign_keys=ON should reject invalid foreign-key references."""

    orphan_page = DocumentPage(
        document_id=uuid.uuid4(),
        page_number=1,
        extracted_text="Orphan",
        character_count=6,
    )
    db_session.add(orphan_page)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()

    orphan_claim = Claim(
        run_id=uuid.uuid4(),
        text="Orphan claim",
        claim_index=0,
        start_char=0,
        end_char=12,
    )
    db_session.add(orphan_claim)
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_soft_deletion_preserves_historical_records(db_session):
    """Deleting pages and soft-deleting a document must preserve runs, links, and claims."""

    document = Document(
        filename="source.pdf",
        file_path="/uploads/source.pdf",
        content_type="application/pdf",
        page_count=2,
        status="processed",
    )
    document.pages.extend(
        [
            DocumentPage(
                page_number=1,
                extracted_text="Page 1 content.",
                character_count=15,
            ),
            DocumentPage(
                page_number=2,
                extracted_text="Page 2 content.",
                character_count=15,
            ),
        ]
    )

    run = ExtractionRun(
        response_text="Page 1 states X.",
        status="completed",
    )
    run.claims.append(
        Claim(
            text="Page 1 states X.",
            claim_index=0,
            start_char=0,
            end_char=16,
        )
    )

    db_session.add_all([document, run])
    db_session.flush()
    db_session.add(RunDocument(run_id=run.id, document_id=document.id))
    db_session.commit()

    # Simulate soft-deletion workflow: mark deleted, clear file_path, remove pages.
    document.status = "deleted"
    document.file_path = None
    document.pages.clear()
    db_session.commit()
    db_session.expire_all()

    remaining_pages = db_session.scalars(
        select(DocumentPage).where(DocumentPage.document_id == document.id)
    ).all()
    assert remaining_pages == []

    preserved_doc = db_session.get(Document, document.id)
    assert preserved_doc is not None
    assert preserved_doc.status == "deleted"
    assert preserved_doc.file_path is None

    preserved_links = db_session.scalars(
        select(RunDocument).where(RunDocument.document_id == document.id)
    ).all()
    assert len(preserved_links) == 1
    assert preserved_links[0].run_id == run.id

    preserved_run = db_session.get(ExtractionRun, run.id)
    assert preserved_run is not None
    assert len(preserved_run.claims) == 1
    assert preserved_run.claims[0].text == "Page 1 states X."
