"""Shared API dependencies."""

from fastapi import Request

from app.services.evidence_retrieval import EvidenceRetrievalService


def get_evidence_retrieval_service(
    request: Request,
) -> EvidenceRetrievalService:
    """Return the application-scoped evidence retrieval service."""

    return request.app.state.retrieval_service
