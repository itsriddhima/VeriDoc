"""AGPL license and corresponding source-code metadata endpoint."""

from fastapi import APIRouter, status

from ...core.config import settings

router = APIRouter()


def format_legal_description() -> str:
    """Build the OpenAPI license/source notice consistently with GET /legal."""

    notice = (
        f"Licensed under {settings.license_spdx}. "
        f"Corresponding Source: {settings.source_code_url}"
    )
    if settings.deployed_revision:
        return f"{notice} (revision: {settings.deployed_revision})"
    return (
        f"{notice} (development default; configure VERIDOC_SOURCE_CODE_URL "
        "with an immutable commit permalink and VERIDOC_DEPLOYED_REVISION "
        "for hosted deployments)"
    )


@router.get("/legal", status_code=status.HTTP_200_OK, tags=["legal"])
async def legal_info():
    """Return license and Corresponding Source metadata (AGPL-3.0-only, Section 13)."""

    return {
        "project": "VeriDoc",
        "version": settings.app_version,
        "license": settings.license_spdx,
        "license_url": settings.license_url,
        "source_code_url": settings.source_code_url,
        "deployed_revision": settings.deployed_revision,
        "third_party_notices": (
            "Third-party dependencies, models, datasets, and user documents remain "
            "under their respective licenses. See THIRD_PARTY_NOTICES.md in the "
            "corresponding source repository (PyMuPDF is used under GNU AGPLv3)."
        ),
    }
