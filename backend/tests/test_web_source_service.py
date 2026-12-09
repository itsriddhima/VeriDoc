"""Unit tests for web-source ingestion, indexing, retrieval, and lifecycle."""

from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.core.database import Base, create_db_engine, create_session_factory
from app.models.web_source import WebPage, WebSource
from app.services.html_extractor import HTMLExtractionError, HTMLExtractor
from app.services.text_chunker import TextChunker
from app.services.web_fetcher import (
    BlockedDestinationError,
    WebFetcher,
    WebFetchError,
)
from app.services.web_source_service import (
    WebSourceIndexingError,
    WebSourceNotFoundError,
    WebSourcePersistenceError,
    WebSourceService,
    WebSourceStateError,
    _normalize_url_for_identity,
)


@pytest.fixture
def db_session(tmp_path):
    """Give each test an isolated SQLite database."""
    engine = create_db_engine(
        f"sqlite:///{(tmp_path / 'web_test.db').as_posix()}"
    )
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)
    session = session_factory()

    try:
        yield session
    finally:
        session.close()
        engine.dispose()


class FakeRetrievalService:
    """Deterministic retrieval boundary; unit tests must not open Qdrant."""

    def __init__(self):
        self.text_chunker = TextChunker()
        self.indexed_sources = []
        self.deleted_sources = []
        self.retrieve_calls = []
        self.index_error = None
        self.delete_error = None

    def index_chunks(self, *, source_type, source_id, chunks):
        chunks = list(chunks)
        if self.index_error is not None:
            raise self.index_error
        self.indexed_sources.append(
            {"source_type": source_type, "source_id": source_id, "chunks": chunks}
        )
        return len(chunks)

    def retrieve(self, **kwargs):
        self.retrieve_calls.append(kwargs)
        return []

    def delete_source(self, *, source_type, source_id):
        if self.delete_error is not None:
            raise self.delete_error
        self.deleted_sources.append((source_type, source_id))



class StaticFetcher:
    """Fetcher test double that returns a known response."""

    def __init__(
        self,
        html: bytes,
        *,
        requested_url=None,
        final_url=None,
        status_code=200,
    ):
        self.html = html.decode("utf-8")
        self.requested_url = requested_url
        self.final_url = final_url
        self.status_code = status_code
        self.calls = []

    def fetch(self, url):
        self.calls.append(url)

        return SimpleNamespace(
            requested_url=self.requested_url or url,
            final_url=self.final_url or url,
            html=self.html,
            content_type="text/html; charset=utf-8",
            status_code=self.status_code,
        )



def make_http_fetcher(html: bytes, status_code: int = 200):
    """Build a real WebFetcher with deterministic DNS and HTTP transport."""
    return WebFetcher(
        dns_resolver=lambda _host, _port: ["93.184.216.34"],
        transport=httpx.MockTransport(
            lambda _request: httpx.Response(
                status_code,
                headers={"Content-Type": "text/html; charset=utf-8"},
                content=html,
            )
        ),
    )


def make_service(
    db_session,
    html: bytes = b"<html><body><p>Evidence text.</p></body></html>",
    *,
    fetcher=None,
    retrieval_service=None,
    extractor=None,
):
    """Construct the service with all external boundaries injected."""
    return WebSourceService(
        db=db_session,
        fetcher=fetcher if fetcher is not None else StaticFetcher(html),
        extractor=extractor if extractor is not None else HTMLExtractor(),
        retrieval_service=(
            retrieval_service
            if retrieval_service is not None
            else FakeRetrievalService()
        ),
    )


def source_rows(db_session):
    return db_session.scalars(select(WebSource)).all()


def page_rows(db_session):
    return db_session.scalars(select(WebPage)).all()


def test_ingest_persists_source_page_and_indexes_evidence(db_session):
    html = (
        b"<html><head><title>Climate Report</title></head>"
        b"<body><p>CO2 levels rose.</p></body></html>"
    )
    retrieval = FakeRetrievalService()
    result = make_service(
        db_session, html, retrieval_service=retrieval
    ).ingest_url("https://example.com/climate")

    assert result.web_source.original_url == "https://example.com/climate"
    assert result.web_source.canonical_url == "https://example.com/climate"
    assert result.web_source.title == "Climate Report"
    assert result.web_source.status == "completed"
    assert result.web_page.web_source_id == result.web_source.id
    assert result.web_page.extracted_text == "CO2 levels rose."
    assert len(result.web_page.content_hash) == 64
    assert result.indexed_chunk_count == len(
        retrieval.indexed_sources[0]["chunks"]
    )
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1

    indexed = retrieval.indexed_sources[0]
    assert indexed["source_type"] == "web"
    assert indexed["source_id"] == str(result.web_source.id)
    assert indexed["chunks"]
    assert indexed["chunks"][0].locator_type == "url"
    assert indexed["chunks"][0].locator == {
        "url": "https://example.com/climate"
    }


def test_reingestion_updates_existing_source_and_page_without_duplicates(
    db_session,
):
    retrieval = FakeRetrievalService()
    first = make_service(
        db_session,
        b"<html><title>V1</title><body><p>Version one.</p></body></html>",
        retrieval_service=retrieval,
    ).ingest_url("https://example.com/doc")
    second = make_service(
        db_session,
        b"<html><title>V2</title><body><p>Version two.</p></body></html>",
        retrieval_service=retrieval,
    ).ingest_url("https://example.com/doc")

    assert second.web_source.id == first.web_source.id
    assert second.web_page.id == first.web_page.id
    assert second.web_source.title == "V2"
    assert second.web_page.extracted_text == "Version two."
    assert second.web_source.status == "completed"
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1
    assert len(retrieval.indexed_sources) == 2


def test_redirect_destination_change_replaces_the_existing_page(db_session):
    """A changed redirect must not leave stale page content in the source."""
    retrieval = FakeRetrievalService()
    fetcher = StaticFetcher(
        b"<html><title>Original</title><body><p>Old destination evidence.</p></body></html>",
        requested_url="https://example.com/article",
        final_url="https://example.com/article-v1",
    )
    service = make_service(
        db_session,
        fetcher=fetcher,
        retrieval_service=retrieval,
    )

    first = service.ingest_url("https://example.com/article")

    # The same submitted URL now redirects to a different destination.
    fetcher.final_url = "https://example.com/article-v2"
    fetcher.html = (
        "<html><title>Updated</title>"
        "<body><p>New destination evidence.</p></body></html>"
    )

    second = service.reingest_source(str(first.web_source.id))

    assert second.web_source.id == first.web_source.id
    assert second.web_page.id == first.web_page.id
    assert second.web_page.url == "https://example.com/article-v2"
    assert second.web_page.canonical_url == "https://example.com/article-v2"
    assert second.web_page.extracted_text == "New destination evidence."
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1

    latest_chunks = retrieval.indexed_sources[-1]["chunks"]
    indexed_text = " ".join(chunk.text for chunk in latest_chunks)
    assert "New destination evidence." in indexed_text
    assert "Old destination evidence." not in indexed_text


def test_failed_fetch_during_reingestion_preserves_existing_page(db_session):
    """A network failure must not overwrite the last successfully fetched page."""
    retrieval = FakeRetrievalService()
    first = make_service(
        db_session,
        b"<html><title>Stable</title><body><p>Previously verified text.</p></body></html>",
        retrieval_service=retrieval,
    ).ingest_url("https://example.com/stable")

    class FailingFetcher:
        def fetch(self, _url):
            raise WebFetchError("temporary network failure")

    service = make_service(
        db_session,
        fetcher=FailingFetcher(),
        retrieval_service=retrieval,
    )

    with pytest.raises(WebFetchError):
        service.reingest_source(str(first.web_source.id))

    db_session.expire_all()
    stored_source = db_session.get(WebSource, first.web_source.id)
    stored_pages = page_rows(db_session)

    assert stored_source.status == "completed"
    assert len(stored_pages) == 1
    assert stored_pages[0].id == first.web_page.id
    assert stored_pages[0].extracted_text == "Previously verified text."
    assert len(retrieval.indexed_sources) == 1


def test_failed_extraction_during_reingestion_preserves_existing_page(db_session):
    """An extraction failure must preserve the previous persisted evidence."""
    retrieval = FakeRetrievalService()
    first = make_service(
        db_session,
        b"<html><title>Stable</title><body><p>Previously stored text.</p></body></html>",
        retrieval_service=retrieval,
    ).ingest_url("https://example.com/stable")

    service = make_service(
        db_session,
        b"<html><body><script>const value = 1;</script></body></html>",
        retrieval_service=retrieval,
    )

    with pytest.raises(HTMLExtractionError):
        service.reingest_source(str(first.web_source.id))

    db_session.expire_all()
    stored_source = db_session.get(WebSource, first.web_source.id)
    stored_pages = page_rows(db_session)

    assert stored_source.status == "completed"
    assert len(stored_pages) == 1
    assert stored_pages[0].id == first.web_page.id
    assert stored_pages[0].extracted_text == "Previously stored text."
    assert len(retrieval.indexed_sources) == 1


def test_reingestion_recovers_after_indexing_failure(db_session):
    """A retry must rebuild the index and restore the completed state."""
    retrieval = FakeRetrievalService()
    retrieval.index_error = RuntimeError("temporary indexing failure")
    service = make_service(
        db_session,
        b"<html><body><p>Retryable evidence.</p></body></html>",
        retrieval_service=retrieval,
    )

    with pytest.raises(WebSourceIndexingError):
        service.ingest_url("https://example.com/retry-index")

    source = source_rows(db_session)[0]
    assert source.status == "index_failed"

    retrieval.index_error = None
    result = service.reingest_source(str(source.id))

    assert result.web_source.status == "completed"
    assert result.indexed_chunk_count > 0
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1
    assert len(retrieval.indexed_sources) == 1


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("HTTPS://EXAMPLE.COM:443/document#section",
         "https://example.com/document"),
        ("http://EXAMPLE.COM:80/document", "http://example.com/document"),
        ("https://example.com", "https://example.com/"),
        ("https://example.com/doc?v=2#part",
         "https://example.com/doc?v=2"),
        ("https://bücher.example/document",
         "https://xn--bcher-kva.example/document"),
        ("https://[2001:db8::1]:443/a", "https://[2001:db8::1]/a"),
    ],
)
def test_url_identity_normalization(url, expected):
    assert _normalize_url_for_identity(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not-a-url",
        "ftp://example.com/file",
        "https:///missing-host",
        "https://user:password@example.com/",
        "https://example.com:invalid/",
        "https://example.com:70000/",
        "https://example.com/a b",
        "https://example.com\\@127.0.0.1/",
    ],
)
def test_url_identity_rejects_invalid_urls(url):
    with pytest.raises(ValueError):
        _normalize_url_for_identity(url)


def test_invalid_input_url_is_rejected_before_fetch(db_session):
    fetcher = StaticFetcher(b"<html><body><p>Text.</p></body></html>")
    service = make_service(db_session, fetcher=fetcher)

    with pytest.raises(ValueError):
        service.ingest_url("not-a-url")

    assert fetcher.calls == []
    assert source_rows(db_session) == []
    assert page_rows(db_session) == []


def test_equivalent_requested_url_reuses_existing_canonical_source(db_session):
    existing = WebSource(
        original_url="https://example.com/old",
        canonical_url="https://example.com/document",
        status="completed",
    )
    db_session.add(existing)
    db_session.commit()

    fetcher = StaticFetcher(
        b"<html><title>Updated</title><body><p>New text.</p></body></html>",
        requested_url="HTTPS://EXAMPLE.COM:443/document#section",
        final_url="https://example.com/document",
    )
    result = make_service(db_session, fetcher=fetcher).ingest_url(
        "https://example.com/document"
    )

    assert result.web_source.id == existing.id
    assert result.web_source.title == "Updated"
    assert result.web_page.extracted_text == "New text."
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1


def test_redirect_matching_two_sources_raises_conflict(db_session):
    db_session.add_all(
        [
            WebSource(
                original_url="https://example.com/start",
                canonical_url="https://example.com/start",
                status="completed",
            ),
            WebSource(
                original_url="https://example.com/final",
                canonical_url="https://example.com/final",
                status="completed",
            ),
        ]
    )
    db_session.commit()

    fetcher = StaticFetcher(
        b"<html><body><p>Redirected content.</p></body></html>",
        requested_url="https://example.com/start",
        final_url="https://example.com/final",
    )
    with pytest.raises(WebSourcePersistenceError):
        make_service(db_session, fetcher=fetcher).ingest_url(
            "https://example.com/start"
        )

    assert len(source_rows(db_session)) == 2
    assert page_rows(db_session) == []


def test_blocked_fetch_does_not_persist_records(db_session):
    service = make_service(db_session, fetcher=WebFetcher())

    with pytest.raises(BlockedDestinationError):
        service.ingest_url("http://127.0.0.1/secret")

    assert source_rows(db_session) == []
    assert page_rows(db_session) == []


def test_http_error_does_not_persist_records(db_session):
    html = b"<html><body><p>Not found.</p></body></html>"
    service = make_service(
        db_session,
        html,
        fetcher=make_http_fetcher(html, status_code=404),
    )

    with pytest.raises(WebFetchError):
        service.ingest_url("https://example.com/missing")

    assert source_rows(db_session) == []
    assert page_rows(db_session) == []


def test_extraction_failure_does_not_persist_records(db_session):
    service = make_service(
        db_session,
        b"<html><body><script>const value = 1;</script></body></html>",
    )

    with pytest.raises(HTMLExtractionError):
        service.ingest_url("https://example.com/empty")

    assert source_rows(db_session) == []
    assert page_rows(db_session) == []


def test_database_failure_rolls_back_and_session_remains_usable(
    db_session, monkeypatch
):
    service = make_service(db_session)
    original_commit = db_session.commit

    def fail_commit():
        raise SQLAlchemyError("Simulated database failure")

    monkeypatch.setattr(db_session, "commit", fail_commit)
    with pytest.raises(WebSourcePersistenceError):
        service.ingest_url("https://example.com/fail")

    assert source_rows(db_session) == []
    assert page_rows(db_session) == []

    monkeypatch.setattr(db_session, "commit", original_commit)
    result = service.ingest_url("https://example.com/retry")
    assert result.web_source.status == "completed"
    assert len(source_rows(db_session)) == 1
    assert len(page_rows(db_session)) == 1


def test_indexing_failure_persists_source_as_index_failed(db_session):
    retrieval = FakeRetrievalService()
    retrieval.index_error = RuntimeError("simulated vector-store failure")
    service = make_service(db_session, retrieval_service=retrieval)

    with pytest.raises(WebSourceIndexingError):
        service.ingest_url("https://example.com/index-failure")

    source = source_rows(db_session)[0]
    assert source.status == "index_failed"
    assert len(page_rows(db_session)) == 1
    with pytest.raises(WebSourceStateError):
        service.retrieve_evidence(str(source.id), "evidence")


def test_retrieval_is_scoped_to_requested_completed_source(db_session):
    retrieval = FakeRetrievalService()
    result = make_service(
        db_session, retrieval_service=retrieval
    ).ingest_url("https://example.com/evidence")

    passages = make_service(
        db_session, retrieval_service=retrieval
    ).retrieve_evidence(str(result.web_source.id), "evidence query", top_k=3)

    assert passages == []
    assert retrieval.retrieve_calls == [
        {
            "query": "evidence query",
            "top_k": 3,
            "source_type": "web",
            "source_id": str(result.web_source.id),
        }
    ]


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retrieval_rejects_invalid_query(db_session, query):
    service = make_service(db_session)
    with pytest.raises(ValueError):
        service.retrieve_evidence(
            "00000000-0000-0000-0000-000000000000", query
        )


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5, "3"])
def test_retrieval_rejects_invalid_top_k(db_session, top_k):
    result = make_service(db_session).ingest_url("https://example.com/doc")
    service = make_service(db_session)

    with pytest.raises(ValueError):
        service.retrieve_evidence(str(result.web_source.id), "query", top_k)


def test_delete_source_removes_vectors_and_soft_deletes_record(db_session):
    retrieval = FakeRetrievalService()
    result = make_service(
        db_session, retrieval_service=retrieval
    ).ingest_url("https://example.com/delete")
    service = make_service(db_session, retrieval_service=retrieval)

    service.delete_source(str(result.web_source.id))

    assert retrieval.deleted_sources == [("web", str(result.web_source.id))]
    assert db_session.get(WebSource, result.web_source.id).status == "deleted"
    assert len(page_rows(db_session)) == 1
    with pytest.raises(WebSourceNotFoundError):
        service.get_source(str(result.web_source.id))


def test_failed_vector_deletion_keeps_source_deletion_pending(db_session):
    retrieval = FakeRetrievalService()
    result = make_service(
        db_session, retrieval_service=retrieval
    ).ingest_url("https://example.com/delete-retry")
    retrieval.delete_error = RuntimeError("temporary vector-store failure")
    service = make_service(db_session, retrieval_service=retrieval)

    with pytest.raises(WebSourceIndexingError):
        service.delete_source(str(result.web_source.id))

    assert db_session.get(WebSource, result.web_source.id).status == (
        "deletion_pending"
    )

    retrieval.delete_error = None
    service.delete_source(str(result.web_source.id))
    assert db_session.get(WebSource, result.web_source.id).status == "deleted"
    assert retrieval.deleted_sources == [("web", str(result.web_source.id))]


def test_list_sources_validates_pagination(db_session):
    service = make_service(db_session)
    for offset, limit in [(-1, 10), (0, 0), (True, 10), (0, True)]:
        with pytest.raises(ValueError):
            service.list_sources(offset=offset, limit=limit)


def test_unknown_source_id_raises_not_found(db_session):
    with pytest.raises(WebSourceNotFoundError):
        make_service(db_session).get_source("not-a-uuid")
