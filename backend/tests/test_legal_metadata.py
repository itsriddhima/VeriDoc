"""Tests for AGPL license and source-code availability metadata."""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import create_app


def _make_bare_client() -> TestClient:
    """Create a TestClient without invoking external-service lifespan startup."""
    return TestClient(create_app())


def test_legal_endpoint_returns_agpl_and_source_metadata():
    client = _make_bare_client()

    response = client.get("/legal")

    assert response.status_code == 200
    payload = response.json()
    assert payload["project"] == "VeriDoc"
    assert payload["version"] == settings.app_version
    assert payload["license"] == "AGPL-3.0-only"
    assert payload["license_url"] == settings.license_url
    assert payload["source_code_url"] == settings.source_code_url
    assert payload["deployed_revision"] == settings.deployed_revision
    assert "PyMuPDF" in payload["third_party_notices"]
    assert set(payload.keys()) == {
        "project",
        "version",
        "license",
        "license_url",
        "source_code_url",
        "deployed_revision",
        "third_party_notices",
    }


def test_legal_endpoint_and_openapi_reflect_configured_source_override(monkeypatch):
    monkeypatch.setattr(
        settings,
        "source_code_url",
        "https://example.org/org/veridoc-fork",
    )
    monkeypatch.setattr(settings, "deployed_revision", "abc1234")

    client = _make_bare_client()

    legal_resp = client.get("/legal")
    assert legal_resp.status_code == 200
    legal_payload = legal_resp.json()
    assert legal_payload["source_code_url"] == "https://example.org/org/veridoc-fork"
    assert legal_payload["deployed_revision"] == "abc1234"

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    info = openapi_resp.json()["info"]
    assert info["license"]["name"] == "AGPL-3.0-only"
    assert info["license"]["identifier"] == "AGPL-3.0-only"
    assert info["license"]["url"] == settings.license_url
    assert "https://example.org/org/veridoc-fork" in info["description"]
    assert "abc1234" in info["description"]


def test_health_endpoint_unchanged():
    client = _make_bare_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
