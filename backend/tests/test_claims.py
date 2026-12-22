"""Integration tests for claim extraction API."""

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.api.routes.claims import get_claim_extraction_service
from app.core.database import (
    Base,
    create_db_engine,
    create_session_factory,
    get_db,
)
from app.main import app
from app.models import Claim, ExtractionRun
from app.schemas.claim import ClaimExtractionResponse, ExtractedClaim


client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_database(tmp_path):
    """Use a fresh SQLite database for each claim API test."""

    engine = create_db_engine(f"sqlite:///{(tmp_path / 'claims_api.db').as_posix()}")
    Base.metadata.create_all(bind=engine)
    session_factory = create_session_factory(engine)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield session_factory
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_extract_claims_multiple_sentences():
    """POST /api/v1/claims/extract returns ordered sentences with exact offsets."""

    text = "The sky is blue. Water boils at 100 degrees Celsius."
    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": text},
    )

    assert response.status_code == 200
    data = response.json()

    assert data["total_claims"] == 2
    assert len(data["claims"]) == 2

    first, second = data["claims"]
    assert first == {
        "text": "The sky is blue.",
        "claim_index": 0,
        "start_char": 0,
        "end_char": 16,
    }
    assert text[first["start_char"] : first["end_char"]] == first["text"]

    assert second == {
        "text": "Water boils at 100 degrees Celsius.",
        "claim_index": 1,
        "start_char": 17,
        "end_char": 52,
    }
    assert text[second["start_char"] : second["end_char"]] == second["text"]


def test_extract_claims_persists_run_and_ordered_claims(isolated_database):
    """A successful request persists the original response and claim provenance."""

    first_sentence = (
        "The company launched its product, and the board approved the acquisition."
    )
    second_sentence = "The agency funded the project."
    text = f"{first_sentence} {second_sentence}"
    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": text},
    )

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["total_claims"] == 3

    with isolated_database() as session:
        runs = session.scalars(select(ExtractionRun)).all()
        assert len(runs) == 1
        run = runs[0]
        assert run.response_text == text
        assert run.status == "completed"
        persisted_claims = session.scalars(
            select(Claim)
            .where(Claim.run_id == run.id)
            .order_by(Claim.claim_index)
        ).all()

        assert [
            (claim.text, claim.claim_index, claim.start_char, claim.end_char)
            for claim in persisted_claims
        ] == [
            ("The company launched its product.", 0, 0, len(first_sentence)),
            ("the board approved the acquisition.", 1, 0, len(first_sentence)),
            (
                second_sentence,
                2,
                len(first_sentence) + 1,
                len(text),
            ),
        ]
        assert [
            {
                "text": claim.text,
                "claim_index": claim.claim_index,
                "start_char": claim.start_char,
                "end_char": claim.end_char,
            }
            for claim in persisted_claims
        ] == response_data["claims"]


def test_empty_extraction_persists_run_without_claims(isolated_database):
    """Whitespace-only input creates a completed run with no claim rows."""

    text = "   "
    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": text},
    )

    assert response.status_code == 200
    assert response.json() == {"claims": [], "total_claims": 0}
    with isolated_database() as session:
        runs = session.scalars(select(ExtractionRun)).all()
        assert len(runs) == 1
        assert runs[0].response_text == text
        assert runs[0].status == "completed"
        assert session.scalars(select(Claim)).all() == []


@pytest.mark.parametrize("failure_point", ["flush", "commit"])
def test_persistence_failure_rolls_back_and_returns_500(
    isolated_database,
    monkeypatch,
    failure_point,
):
    """Insert or commit failure must leave no run or claim rows."""

    def fail():
        raise SQLAlchemyError(f"simulated {failure_point} failure")

    def override_failing_db():
        db = isolated_database()
        monkeypatch.setattr(db, failure_point, fail)
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_failing_db
    try:
        response = client.post(
            "/api/v1/claims/extract",
            json={"response_text": "The company approved the proposal."},
        )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 500
    with isolated_database() as session:
        assert session.scalars(select(ExtractionRun)).all() == []
        assert session.scalars(select(Claim)).all() == []


def test_extract_claims_empty_text_returns_422():
    """Empty response_text should be rejected with HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": ""},
    )

    assert response.status_code == 422


def test_extract_claims_missing_field_returns_422():
    """Missing response_text should be rejected with HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={},
    )

    assert response.status_code == 422


def test_extract_claims_oversized_text_returns_422():
    """response_text exceeding 100,000 characters should return HTTP 422."""

    response = client.post(
        "/api/v1/claims/extract",
        json={"response_text": "a" * 100_001},
    )

    assert response.status_code == 422


def test_extract_claims_delegates_to_injected_service():
    """Endpoint should delegate extraction to the injected ClaimExtractionService."""

    captured: list[str] = []

    class StubClaimExtractionService:
        def extract(self, response_text: str) -> ClaimExtractionResponse:
            captured.append(response_text)
            return ClaimExtractionResponse(
                claims=[
                    ExtractedClaim(
                        text="Stubbed claim.",
                        claim_index=0,
                        start_char=0,
                        end_char=14,
                    )
                ],
                total_claims=1,
            )

    app.dependency_overrides[get_claim_extraction_service] = (
        lambda: StubClaimExtractionService()
    )
    try:
        response = client.post(
            "/api/v1/claims/extract",
            json={"response_text": "Input text."},
        )
    finally:
        app.dependency_overrides.pop(get_claim_extraction_service, None)

    assert response.status_code == 200
    assert captured == ["Input text."]
    assert response.json() == {
        "claims": [
            {
                "text": "Stubbed claim.",
                "claim_index": 0,
                "start_char": 0,
                "end_char": 14,
            }
        ],
        "total_claims": 1,
    }
