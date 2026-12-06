
"""FastAPI entry point for VeriDoc backend."""

from fastapi import FastAPI

from .api.routes import claims, documents, health
from .core.config import settings


def create_app() -> FastAPI:
    """Create and configure the VeriDoc FastAPI application."""

    app = FastAPI(
        title=settings.app_title,
        description=settings.app_description,
        version=settings.app_version,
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

    return app


app = create_app()
