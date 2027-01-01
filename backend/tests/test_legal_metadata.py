"""Tests for AGPL license and deployment-specific source-code metadata."""

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings, settings
from app.main import create_app


def _make_bare_client() -> TestClient:
    """Create a TestClient without invoking external-service lifespan startup."""
    return TestClient(create_app())


def test_legal_endpoint_default_local_development_behavior(monkeypatch):
    monkeypatch.setattr(settings, "deployed_revision", None)
    client = _make_bare_client()

    legal_resp = client.get("/legal")
    assert legal_resp.status_code == 200
    payload = legal_resp.json()
    assert payload["project"] == "VeriDoc"
    assert payload["version"] == settings.app_version
    assert payload["license"] == "AGPL-3.0-only"
    assert payload["license_url"] == settings.license_url
    assert payload["source_code_url"] == settings.source_code_url
    assert payload["deployed_revision"] is None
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

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    info = openapi_resp.json()["info"]
    assert info["license"]["identifier"] == payload["license"]
    assert info["license"]["url"] == payload["license_url"]
    assert payload["source_code_url"] in info["description"]
    assert "development default" in info["description"]


def test_settings_accepts_immutable_source_url_and_revision_env(monkeypatch):
    sha = "0123456789abcdef0123456789abcdef01234567"
    immutable_url = f"https://github.com/itsriddhima/VeriDoc/tree/{sha}"
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", immutable_url)
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", f"  {sha}  ")

    loaded = Settings(_env_file=None)

    assert loaded.source_code_url == immutable_url
    assert loaded.deployed_revision == sha


def test_settings_normalizes_blank_deployed_revision_to_none(monkeypatch):
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", "   ")

    loaded = Settings(_env_file=None)

    assert loaded.deployed_revision is None


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://user:secret-token@github.com/itsriddhima/VeriDoc",
        "file:///c:/secret/repo",
        "/var/app/veridoc",
        "https://github.com/itsriddhima/VeriDoc with spaces",
        "",
    ],
)
def test_settings_rejects_unsafe_legal_urls(monkeypatch, bad_url):
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", bad_url)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_legal_endpoint_and_openapi_are_consistent_for_deployed_revision(monkeypatch):
    sha = "fedcba9876543210fedcba9876543210fedcba98"
    immutable_url = f"https://example.org/org/veridoc-fork/tree/{sha}"
    monkeypatch.setattr(settings, "source_code_url", immutable_url)
    monkeypatch.setattr(settings, "deployed_revision", sha)

    client = _make_bare_client()

    legal_resp = client.get("/legal")
    assert legal_resp.status_code == 200
    legal_payload = legal_resp.json()
    assert legal_payload["source_code_url"] == immutable_url
    assert legal_payload["deployed_revision"] == sha

    openapi_resp = client.get("/openapi.json")
    assert openapi_resp.status_code == 200
    info = openapi_resp.json()["info"]
    assert info["license"]["name"] == legal_payload["license"]
    assert info["license"]["identifier"] == legal_payload["license"]
    assert info["license"]["url"] == legal_payload["license_url"]
    assert legal_payload["source_code_url"] in info["description"]
    assert legal_payload["deployed_revision"] in info["description"]
    assert "development default" not in info["description"]


def test_health_endpoint_unchanged():
    client = _make_bare_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
