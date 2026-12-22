"""Shared API dependencies."""

from fastapi import Request

from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.verification_pipeline import VerificationPipelineService


def get_evidence_retrieval_service(
    request: Request,
) -> EvidenceRetrievalService:
    """Return the application-scoped evidence retrieval service."""

    return request.app.state.retrieval_service


def get_verification_pipeline_service(
    request: Request,
) -> VerificationPipelineService:
    """Return the application-scoped verification pipeline service."""

    return request.app.state.verification_pipeline_service
