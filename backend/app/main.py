"""FastAPI entry point for VeriDoc backend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.routes import claims, documents, health, web_sources
from .core.config import settings
from .services.evidence_retrieval import EvidenceRetrievalService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application-scoped infrastructure."""

    retrieval_service = EvidenceRetrievalService()
    app.state.retrieval_service = retrieval_service

    try:
        yield
    finally:
        retrieval_service.close()


def create_app() -> FastAPI:
    """Create and configure the VeriDoc FastAPI application."""

    app = FastAPI(
        title=settings.app_title,
        description=settings.app_description,
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.include_router(health.router)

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

    return app


app = create_app()
