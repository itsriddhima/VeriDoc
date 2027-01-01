"""Tests for AGPL license and immutable deployed source-code metadata."""

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings, settings
from app.main import create_app

_SHA = "0123456789abcdef0123456789abcdef01234567"
_OTHER_SHA = "fedcba9876543210fedcba9876543210fedcba98"


def _make_bare_client() -> TestClient:
    """Create a TestClient without invoking external-service lifespan startup."""
    return TestClient(create_app())


def test_legal_endpoint_default_local_development_behavior(monkeypatch):
    monkeypatch.delenv("VERIDOC_SOURCE_CODE_URL", raising=False)
    monkeypatch.delenv("VERIDOC_DEPLOYED_REVISION", raising=False)
    loaded = Settings(_env_file=None)
    assert loaded.source_code_url == "https://github.com/itsriddhima/VeriDoc"
    assert loaded.deployed_revision is None

    monkeypatch.setattr(settings, "source_code_url", loaded.source_code_url)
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


@pytest.mark.parametrize(
    "url_template",
    [
        "https://github.com/itsriddhima/VeriDoc/tree/{sha}",
        "https://github.com/itsriddhima/VeriDoc/commit/{sha}",
        "https://github.com/itsriddhima/VeriDoc/blob/{sha}/README.md",
        "https://example.org/org/veridoc-fork/tree/{sha}",
    ],
)
def test_settings_accepts_matching_full_sha_path_segment(monkeypatch, url_template):
    immutable_url = url_template.format(sha=_SHA)
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", immutable_url)
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", _SHA)

    loaded = Settings(_env_file=None)

    assert loaded.source_code_url == immutable_url
    assert loaded.deployed_revision == _SHA


def test_settings_normalizes_whitespace_and_uppercase_sha(monkeypatch):
    upper_sha = _SHA.upper()
    immutable_url = f"https://github.com/itsriddhima/VeriDoc/tree/{upper_sha}"
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", immutable_url)
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", f"  {upper_sha}  ")

    loaded = Settings(_env_file=None)

    assert loaded.source_code_url == immutable_url
    assert loaded.deployed_revision == _SHA


def test_settings_normalizes_blank_deployed_revision_to_none(monkeypatch):
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", "   ")

    loaded = Settings(_env_file=None)

    assert loaded.deployed_revision is None


@pytest.mark.parametrize(
    "bad_revision",
    [
        _SHA[:7],  # short hash
        _SHA[:39],  # shorter than 40 chars
        f"{_SHA}a",  # longer than 40 chars
        "g" * 40,  # non-hexadecimal
        f"{_SHA[:-1]}z",  # non-hexadecimal character
        "main",
        "latest",
        "production",
        "abc123",
        "revision-1",
    ],
)
def test_settings_rejects_invalid_deployed_revision(monkeypatch, bad_revision):
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", f"https://github.com/itsriddhima/VeriDoc/tree/{bad_revision}")
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", bad_revision)

    with pytest.raises(ValidationError, match="40-character hexadecimal"):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    "mismatched_url",
    [
        "https://github.com/itsriddhima/VeriDoc",
        "https://github.com/itsriddhima/VeriDoc/tree/main",
        "https://github.com/itsriddhima/VeriDoc/tree/develop",
        f"https://github.com/itsriddhima/VeriDoc/tree/{_OTHER_SHA}",
        f"https://github.com/itsriddhima/VeriDoc/tree/prefix{_SHA}",
        f"https://github.com/itsriddhima/VeriDoc/tree/{_SHA}suffix",
        f"https://github.com/itsriddhima/VeriDoc/tree/main?rev={_SHA}",
        f"https://github.com/itsriddhima/VeriDoc/tree/main#{_SHA}",
    ],
)
def test_settings_rejects_source_url_not_matching_deployed_revision(
    monkeypatch, mismatched_url
):
    monkeypatch.setenv("VERIDOC_SOURCE_CODE_URL", mismatched_url)
    monkeypatch.setenv("VERIDOC_DEPLOYED_REVISION", _SHA)

    with pytest.raises(ValidationError, match="URL path segment"):
        Settings(_env_file=None)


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
    immutable_url = f"https://example.org/org/veridoc-fork/tree/{_OTHER_SHA}"
    monkeypatch.setattr(settings, "source_code_url", immutable_url)
    monkeypatch.setattr(settings, "deployed_revision", _OTHER_SHA)

    client = _make_bare_client()

    legal_resp = client.get("/legal")
    assert legal_resp.status_code == 200
    legal_payload = legal_resp.json()
    assert legal_payload["source_code_url"] == immutable_url
    assert legal_payload["deployed_revision"] == _OTHER_SHA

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
