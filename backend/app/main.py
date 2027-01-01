"""FastAPI entry point for VeriDoc backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.routes import claims, documents, health, legal, verification, web_sources
from .core.config import settings
from .services.evidence_retrieval import EvidenceRetrievalService
from .services.nli_provider import CrossEncoderNLIProvider
from .services.verification_pipeline import VerificationPipelineService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application-scoped infrastructure."""

    retrieval_service = EvidenceRetrievalService()
    nli_provider = CrossEncoderNLIProvider()
    verification_pipeline_service = VerificationPipelineService(
        retrieval_service=retrieval_service,
        nli_provider=nli_provider,
        enable_overlap_conflict_resolution=settings.enable_overlap_conflict_resolution,
    )
    app.state.retrieval_service = retrieval_service
    app.state.nli_provider = nli_provider
    app.state.verification_pipeline_service = verification_pipeline_service

    try:
        yield
    finally:
        retrieval_service.close()


def create_app() -> FastAPI:
    """Create and configure the VeriDoc FastAPI application."""

    description = (
        f"{settings.app_description}\n\n"
        f"Licensed under {settings.license_spdx}. "
        f"Corresponding Source: {settings.source_code_url}"
    )
    if settings.deployed_revision:
        description = f"{description} (revision: {settings.deployed_revision})"

    app = FastAPI(
        title=settings.app_title,
        description=description,
        version=settings.app_version,
        license_info={
            "name": settings.license_spdx,
            "identifier": settings.license_spdx,
            "url": settings.license_url,
        },
        lifespan=lifespan,
    )

    app.include_router(health.router)
    app.include_router(legal.router)

    app.include_router(
        documents.router,
        prefix="/api/v1",
    )

    app.include_router(
        claims.router,
        prefix="/api/v1",
    )

    app.include_router(
        web_sources.router,
        prefix="/api/v1",
    )

    app.include_router(
        verification.router,
        prefix="/api/v1",
    )

    return app


app = create_app()
