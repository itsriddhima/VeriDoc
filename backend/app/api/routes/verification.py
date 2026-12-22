"""Async API endpoint for the M1.7 end-to-end verification pipeline."""

from __future__ import annotations

import anyio
from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies import get_verification_pipeline_service
from app.schemas.verification_pipeline import (
    VerificationPipelineRequest,
    VerificationPipelineResponse,
)
from app.services.verification_pipeline import (
    ClaimExtractionFailureError,
    InvalidVerificationScopeError,
    PipelineCapacityError,
    PipelineNLIError,
    PipelineRelevanceError,
    PipelineRetrievalError,
    VerificationPipelineError,
    VerificationPipelineService,
    resolve_policy_profile,
)


router = APIRouter(tags=["verification"])

_RETRIEVAL_HTTP_MAP: dict[str, tuple[int, str]] = {
    "invalid_input": (
        status.HTTP_422_UNPROCESSABLE_ENTITY,
        "Evidence retrieval request parameters are invalid.",
    ),
    "embedding_error": (
        status.HTTP_502_BAD_GATEWAY,
        "Evidence embedding service failed.",
    ),
    "vector_store_error": (
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Evidence store is temporarily unavailable.",
    ),
    "unexpected": (
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "Evidence retrieval failed unexpectedly.",
    ),
}


@router.post(
    "/verify",
    response_model=VerificationPipelineResponse,
    status_code=status.HTTP_200_OK,
    description=(
        "Run the integrated VeriDoc M1.7 verification pipeline using MiniLM "
        "window_2 (evaluation candidate, not production-approved). "
        "Offloads CPU-bound inference to a worker thread."
    ),
)
async def verify_claims(
    payload: VerificationPipelineRequest,
    pipeline_service: VerificationPipelineService = Depends(
        get_verification_pipeline_service
    ),
) -> VerificationPipelineResponse:
    """Verify claim(s) against indexed evidence and return a provenance-rich report."""
    policy = resolve_policy_profile(payload.policy_profile)
    try:
        return await anyio.to_thread.run_sync(
            lambda: pipeline_service.verify_text(
                payload.response_text,
                top_k=payload.top_k,
                source_type=payload.source_type,
                source_id=payload.source_id,
                document_id=payload.document_id,
                policy=policy,
            )
        )
    except ClaimExtractionFailureError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Claim extraction failed for the provided text.",
        ) from exc
    except InvalidVerificationScopeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Document or source scope identifier is invalid.",
        ) from exc
    except PipelineRelevanceError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Evidence relevance computation failed.",
        ) from exc
    except PipelineCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Verification service is temporarily at capacity; please retry.",
        ) from exc
    except PipelineRetrievalError as exc:
        code, message = _RETRIEVAL_HTTP_MAP.get(
            exc.error_kind,
            (
                status.HTTP_500_INTERNAL_SERVER_ERROR,
                "Evidence retrieval failed unexpectedly.",
            ),
        )
        raise HTTPException(
            status_code=code,
            detail=message,
        ) from exc
    except PipelineNLIError as exc:
        if exc.is_model_load_error:
            code = status.HTTP_503_SERVICE_UNAVAILABLE
            detail = "Verification model is temporarily unavailable."
        else:
            code = status.HTTP_502_BAD_GATEWAY
            detail = "Verification inference failed."
        raise HTTPException(
            status_code=code,
            detail=detail,
        ) from exc
    except VerificationPipelineError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Verification pipeline failed unexpectedly.",
        ) from exc
