"""Thin end-to-end verification pipeline orchestrator (M1.7).

Connects existing, reviewed components:
    Atomic claim decomposition
    -> Evidence retrieval
    -> Evidence window construction (window_2)
    -> Frozen M1.2 ONNX NLI inference
    -> Conflict-aware verdict aggregation
    -> Claim-level verification report

Architectural invariants:
- Model inference is strictly separate from verdict policy.
- External AI providers remain outside this engine.
- NLI provider failures raise typed exceptions and are NEVER converted into
  ``INSUFFICIENT_EVIDENCE``.
- Compound claims cannot return ``SUPPORTED`` when any required atomic claim
  is ``CONTRADICTED`` or ``INSUFFICIENT_EVIDENCE``.
- Concurrency is bounded via a semaphore so inference queues cannot grow
  without bound.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import re
import threading
import time
from typing import Literal

from app.schemas.verification import EvidenceItem, Verdict
from app.schemas.verification_pipeline import (
    AtomicClaimVerificationReport,
    CompoundClaimVerificationReport,
    ConflictSummary,
    EvidenceProvenanceRecord,
    OverlapGroupSummary,
    PolicyThresholdSummary,
    SourceStanceSummary,
    StageLatencyMs,
    VerificationPipelineResponse,
)
from app.services.claim_decomposer import decompose_sentence
from app.services.claim_extraction import ClaimExtractionService
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.evidence_windowing import EvidenceWindow, build_window_2_windows
from app.services.nli_provider import (
    NLIModelLoadError,
    NLIProvider,
    NLIProviderError,
)
from app.services.text_preprocessor import split_sentences
from app.services.vector_store import VectorStoreError
from app.services.verdict_aggregation import (
    AggregationPolicy,
    ClaimAggregationOutcome,
    WindowNLIObservation,
    aggregate_claim_verdict,
    experimental_m16_aggregation_policy,
    legacy_aggregation_policy,
)


logger = logging.getLogger(__name__)

_POTENTIAL_COMPOUND_CUE = re.compile(
    r"\b(?:and|but|while|whereas|although|though|because|however|yet)\b",
    re.IGNORECASE,
)

_DECOMPOSITION_LIMITATION_MSG = (
    "Existing deterministic claim decomposer cannot guarantee full atomic "
    "decomposition for this compound sentence; treating output conservatively."
)


class VerificationPipelineError(Exception):
    """Base exception for verification pipeline failures."""


class ClaimExtractionFailureError(VerificationPipelineError):
    """Raised when claim extraction/decomposition returns invalid or empty output."""


class PipelineCapacityError(VerificationPipelineError):
    """Raised when the bounded concurrency limit for verification is exhausted."""


RetrievalErrorKind = Literal[
    "invalid_input",
    "embedding_error",
    "vector_store_error",
    "unexpected",
]


class PipelineRetrievalError(VerificationPipelineError):
    """Raised when evidence retrieval fails during verification."""

    def __init__(
        self,
        message: str,
        *,
        error_kind: RetrievalErrorKind = "unexpected",
    ) -> None:
        super().__init__(message)
        self.error_kind: RetrievalErrorKind = error_kind
        self.is_unexpected: bool = error_kind == "unexpected"


class PipelineNLIError(VerificationPipelineError):
    """Raised when the NLI provider fails during inference or model loading."""

    def __init__(self, message: str, *, is_model_load_error: bool = False) -> None:
        super().__init__(message)
        self.is_model_load_error = is_model_load_error


def resolve_policy_profile(profile_name: str) -> AggregationPolicy:
    """Resolve a named aggregation policy profile."""
    if profile_name == "experimental_m1_6":
        return experimental_m16_aggregation_policy()
    if profile_name == "legacy":
        return legacy_aggregation_policy()
    raise ValueError(f"Unknown policy profile: {profile_name!r}")


def _summarize_verdicts(verdicts: Sequence[Verdict]) -> dict[str, int]:
    """Count verdicts across every Verdict category, including zero counts."""
    return {
        Verdict.SUPPORTED.value: sum(1 for v in verdicts if v is Verdict.SUPPORTED),
        Verdict.CONTRADICTED.value: sum(1 for v in verdicts if v is Verdict.CONTRADICTED),
        Verdict.INSUFFICIENT_EVIDENCE.value: sum(
            1 for v in verdicts if v is Verdict.INSUFFICIENT_EVIDENCE
        ),
    }


def _policy_summary(policy: AggregationPolicy) -> PolicyThresholdSummary:
    return PolicyThresholdSummary(
        policy_name=policy.policy_name,
        is_calibrated=False,
        is_production_approved=False,
        min_decisive_probability=policy.min_decisive_probability,
        min_entailment_probability=policy.effective_entailment_threshold,
        min_contradiction_probability=policy.effective_contradiction_threshold,
        min_conflict_probability=policy.min_conflict_probability,
        min_supporting_sources=policy.min_supporting_sources,
    )


def _rollup_verdict(
    verdicts: Sequence[Verdict],
    *,
    decomposition_limitation: str | None = None,
) -> tuple[Verdict, str]:
    """Conservative rollup: SUPPORTED only if every component is SUPPORTED
    and no unresolved decomposition limitation remains.
    """
    if not verdicts:
        return (
            Verdict.INSUFFICIENT_EVIDENCE,
            "No atomic claims were produced for evaluation.",
        )
    if any(v is Verdict.CONTRADICTED for v in verdicts):
        return (
            Verdict.CONTRADICTED,
            "At least one required atomic claim is contradicted by the selected evidence.",
        )
    if decomposition_limitation:
        return (
            Verdict.INSUFFICIENT_EVIDENCE,
            f"Compound claim could not be safely decomposed; returning INSUFFICIENT_EVIDENCE. {decomposition_limitation}",
        )
    if all(v is Verdict.SUPPORTED for v in verdicts):
        return (
            Verdict.SUPPORTED,
            "All required atomic claims are supported by the selected evidence.",
        )
    return (
        Verdict.INSUFFICIENT_EVIDENCE,
        "At least one required atomic claim lacks sufficient evidence or has unresolved conflict.",
    )


def _sanitize_error_message(exc: Exception) -> str:
    """Strip local filesystem paths from error messages surfaced to callers."""
    msg = str(exc)
    # Remove Windows drive paths (e.g. C:\foo\bar or C:/foo/bar)
    msg = re.sub(r"[A-Za-z]:[\\/][^\s'\"]+", "<redacted-path>", msg)
    # Remove Unix absolute paths with >= 2 segments
    msg = re.sub(r"/(?:[A-Za-z0-9._-]+/){2,}[A-Za-z0-9._-]+", "<redacted-path>", msg)
    return msg


class VerificationPipelineService:
    """Orchestrates end-to-end claim verification with bounded concurrency."""

    def __init__(
        self,
        *,
        retrieval_service: EvidenceRetrievalService,
        nli_provider: NLIProvider,
        claim_extraction_service: ClaimExtractionService | None = None,
        window_builder: Callable[[EvidenceItem], tuple[EvidenceWindow, ...]] = build_window_2_windows,
        max_concurrent_verifications: int = 4,
    ) -> None:
        if max_concurrent_verifications < 1:
            raise ValueError("max_concurrent_verifications must be >= 1.")
        self._retrieval_service = retrieval_service
        self._nli_provider = nli_provider
        self._claim_extraction_service = claim_extraction_service or ClaimExtractionService()
        self._window_builder = window_builder
        self._concurrency_semaphore = threading.BoundedSemaphore(max_concurrent_verifications)

    def verify_text(
        self,
        response_text: str,
        *,
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
        policy: AggregationPolicy | None = None,
    ) -> VerificationPipelineResponse:
        """Run the full verification pipeline synchronously (safe for worker threads)."""
        if not self._concurrency_semaphore.acquire(blocking=False):
            logger.warning("Verification pipeline capacity limit reached.")
            raise PipelineCapacityError(
                "Verification service is temporarily at capacity; please retry."
            )

        try:
            return self._run_pipeline(
                response_text=response_text,
                top_k=top_k,
                source_type=source_type,
                source_id=source_id,
                document_id=document_id,
                policy=policy or experimental_m16_aggregation_policy(),
            )
        finally:
            self._concurrency_semaphore.release()

    def _run_pipeline(
        self,
        *,
        response_text: str,
        top_k: int | None,
        source_type: str | None,
        source_id: str | None,
        document_id: str | None,
        policy: AggregationPolicy,
    ) -> VerificationPipelineResponse:
        total_start = time.perf_counter()
        if not isinstance(response_text, str) or not response_text.strip():
            raise ClaimExtractionFailureError("response_text must be non-empty.")

        # Stage 1: Sentence splitting and conservative atomic decomposition.
        t0 = time.perf_counter()
        try:
            sentences = split_sentences(response_text)
        except Exception as exc:
            logger.exception("Claim extraction failed.")
            raise ClaimExtractionFailureError(
                "Claim extraction failed for the provided text."
            ) from exc

        if not sentences:
            raise ClaimExtractionFailureError(
                "Claim extraction produced no candidate sentences."
            )

        decomposed_groups: list[tuple[str, int, int, list[str], str | None]] = []
        for sent in sentences:
            parts = decompose_sentence(sent.text)
            if not parts or any(not p or not p.strip() for p in parts):
                raise ClaimExtractionFailureError(
                    "Claim decomposition produced empty or incomplete claim output."
                )
            limitation: str | None = None
            if len(parts) == 1 and _POTENTIAL_COMPOUND_CUE.search(sent.text):
                limitation = _DECOMPOSITION_LIMITATION_MSG
            decomposed_groups.append(
                (sent.text, sent.start_char, sent.end_char, parts, limitation)
            )
        extraction_ms = (time.perf_counter() - t0) * 1000.0

        retrieval_ms = 0.0
        windowing_ms = 0.0
        nli_ms = 0.0
        aggregation_ms = 0.0

        compound_reports: list[CompoundClaimVerificationReport] = []
        compound_verdicts: list[Verdict] = []
        all_atomic_verdicts: list[Verdict] = []
        global_claim_index = 0

        for orig_text, start_char, end_char, parts, limitation in decomposed_groups:
            atomic_reports: list[AtomicClaimVerificationReport] = []
            for claim_text in parts:
                # Stage 2: Evidence retrieval.
                t_ret = time.perf_counter()
                try:
                    passages = self._retrieval_service.retrieve(
                        query=claim_text,
                        top_k=top_k,
                        source_type=source_type,
                        source_id=source_id,
                        document_id=document_id,
                    )
                except ValueError as exc:
                    logger.warning(
                        "Evidence retrieval rejected input (%s): %s",
                        type(exc).__name__,
                        _sanitize_error_message(exc),
                    )
                    raise PipelineRetrievalError(
                        "Evidence retrieval request parameters are invalid.",
                        error_kind="invalid_input",
                    ) from exc
                except EmbeddingProviderError as exc:
                    logger.error(
                        "Evidence embedding failed (%s): %s",
                        type(exc).__name__,
                        _sanitize_error_message(exc),
                    )
                    raise PipelineRetrievalError(
                        "Evidence embedding service failed.",
                        error_kind="embedding_error",
                    ) from exc
                except VectorStoreError as exc:
                    logger.error(
                        "Vector store retrieval failed (%s): %s",
                        type(exc).__name__,
                        _sanitize_error_message(exc),
                    )
                    raise PipelineRetrievalError(
                        "Evidence store is temporarily unavailable.",
                        error_kind="vector_store_error",
                    ) from exc
                except Exception as exc:
                    logger.exception(
                        "Unexpected evidence retrieval failure (%s).",
                        type(exc).__name__,
                    )
                    raise PipelineRetrievalError(
                        "Evidence retrieval failed unexpectedly.",
                        error_kind="unexpected",
                    ) from exc
                finally:
                    retrieval_ms += (time.perf_counter() - t_ret) * 1000.0

                # Stage 3: Evidence window construction (window_2).
                t_win = time.perf_counter()
                windows: list[EvidenceWindow] = []
                window_items: list[EvidenceItem] = []
                for passage in passages:
                    parent_item = EvidenceItem.from_retrieved_passage(passage)
                    for win in self._window_builder(parent_item):
                        windows.append(win)
                        window_items.append(win.to_evidence_item())
                windowing_ms += (time.perf_counter() - t_win) * 1000.0

                # Stage 4: Frozen M1.2 NLI inference.
                observations: list[WindowNLIObservation] = []
                if window_items:
                    t_nli = time.perf_counter()
                    try:
                        nli_results = self._nli_provider.evaluate(
                            claim_text=claim_text,
                            evidence=window_items,
                        )
                    except NLIModelLoadError as exc:
                        logger.error(
                            "NLI model load failed (%s): %s",
                            type(exc).__name__,
                            _sanitize_error_message(exc),
                        )
                        raise PipelineNLIError(
                            "Verification model is temporarily unavailable.",
                            is_model_load_error=True,
                        ) from exc
                    except NLIProviderError as exc:
                        logger.error(
                            "NLI inference failed (%s): %s",
                            type(exc).__name__,
                            _sanitize_error_message(exc),
                        )
                        raise PipelineNLIError(
                            "Verification inference failed.",
                            is_model_load_error=False,
                        ) from exc
                    except Exception as exc:
                        logger.exception(
                            "Unexpected NLI provider failure (%s).",
                            type(exc).__name__,
                        )
                        raise PipelineNLIError(
                            "Verification inference failed unexpectedly.",
                            is_model_load_error=False,
                        ) from exc
                    finally:
                        nli_ms += (time.perf_counter() - t_nli) * 1000.0

                    if len(nli_results) != len(windows):
                        raise PipelineNLIError(
                            f"NLI provider returned {len(nli_results)} results for {len(windows)} windows."
                        )

                    for win, item, nli_res in zip(windows, window_items, nli_results):
                        observations.append(
                            WindowNLIObservation(
                                window_id=win.window_id,
                                parent_evidence_id=win.parent_evidence_id,
                                source_type=win.source_type,
                                source_id=win.source_id,
                                chunk_index=win.chunk_index,
                                sentence_indices=win.sentence_indices,
                                text=win.text,
                                nli_result=nli_res,
                                evidence=item,
                            )
                        )

                # Stage 5: Conflict-aware verdict aggregation.
                t_agg = time.perf_counter()
                outcome = aggregate_claim_verdict(
                    claim_text=claim_text,
                    observations=observations,
                    policy=policy,
                )
                aggregation_ms += (time.perf_counter() - t_agg) * 1000.0

                atomic_report = self._build_atomic_report(
                    claim_index=global_claim_index,
                    outcome=outcome,
                    observations=observations,
                    windows=windows,
                )
                atomic_reports.append(atomic_report)
                all_atomic_verdicts.append(outcome.verdict)
                global_claim_index += 1

            comp_verdict, comp_reason = _rollup_verdict(
                [r.verdict for r in atomic_reports],
                decomposition_limitation=limitation,
            )
            compound_verdicts.append(comp_verdict)
            compound_reports.append(
                CompoundClaimVerificationReport(
                    original_claim_text=orig_text,
                    start_char=start_char,
                    end_char=end_char,
                    is_decomposed=len(parts) > 1,
                    decomposition_limitation=limitation,
                    overall_verdict=comp_verdict,
                    overall_reason=comp_reason,
                    atomic_claims=atomic_reports,
                )
            )

        overall_verdict, _ = _rollup_verdict(compound_verdicts)
        summary = _summarize_verdicts(all_atomic_verdicts)
        compound_summary = _summarize_verdicts(
            [report.overall_verdict for report in compound_reports]
        )
        total_ms = (time.perf_counter() - total_start) * 1000.0

        logger.info(
            "verification_pipeline_completed claims=%d overall=%s total_ms=%.2f "
            "extraction_ms=%.2f retrieval_ms=%.2f windowing_ms=%.2f nli_ms=%.2f aggregation_ms=%.2f",
            global_claim_index,
            overall_verdict.value,
            total_ms,
            extraction_ms,
            retrieval_ms,
            windowing_ms,
            nli_ms,
            aggregation_ms,
        )

        return VerificationPipelineResponse(
            policy_profile=policy.policy_name,
            policy_thresholds=_policy_summary(policy),
            overall_verdict=overall_verdict,
            verdicts_summary=summary,
            compound_verdicts_summary=compound_summary,
            claims=compound_reports,
            stage_latency_ms=StageLatencyMs(
                extraction_ms=round(extraction_ms, 3),
                retrieval_ms=round(retrieval_ms, 3),
                windowing_ms=round(windowing_ms, 3),
                nli_ms=round(nli_ms, 3),
                aggregation_ms=round(aggregation_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    @staticmethod
    def _build_atomic_report(
        *,
        claim_index: int,
        outcome: ClaimAggregationOutcome,
        observations: Sequence[WindowNLIObservation],
        windows: Sequence[EvidenceWindow],
    ) -> AtomicClaimVerificationReport:
        obs_by_win = {o.window_id: o for o in observations}
        win_by_id = {w.window_id: w for w in windows}
        evidence_records: list[EvidenceProvenanceRecord] = []
        for stance in outcome.stances:
            obs = obs_by_win[stance.window_id]
            win = win_by_id[stance.window_id]
            ev = obs.evidence
            evidence_records.append(
                EvidenceProvenanceRecord(
                    window_id=stance.window_id,
                    evidence_id=ev.evidence_id if ev is not None else stance.nli_evidence_id,
                    parent_evidence_id=stance.parent_evidence_id,
                    source_type=stance.source_type,
                    source_id=stance.source_id,
                    chunk_index=stance.chunk_index,
                    sentence_indices=list(stance.sentence_indices),
                    retrieval_score=win.retrieval_score,
                    text=win.text,
                    is_overlapping=win.is_overlapping,
                    locator_type=ev.locator_type if ev is not None else win.locator_type,
                    locator=dict(ev.locator) if (ev is not None and ev.locator) else None,
                    nli_label=stance.label,
                    nli_scores=obs.nli_result.scores,
                    decisive=stance.decisive,
                    model_id=stance.model_id,
                    model_revision=stance.model_revision,
                    duplicate_window_ids=list(stance.duplicate_window_ids),
                )
            )

        return AtomicClaimVerificationReport(
            claim_index=claim_index,
            claim_text=outcome.claim_text,
            verdict=outcome.verdict,
            reason_code=outcome.reason_code,
            reason=outcome.reason,
            has_conflict=outcome.has_conflict,
            has_disagreement=outcome.has_disagreement,
            independent_supporting_sources=outcome.independent_supporting_sources,
            duplicates_collapsed=outcome.duplicates_collapsed,
            evidence_items=evidence_records,
            conflicts=[
                ConflictSummary(
                    scope=c.scope,
                    entailment_windows=list(c.entailment_windows),
                    contradiction_windows=list(c.contradiction_windows),
                    source_keys=[list(k) for k in c.source_keys],
                )
                for c in outcome.conflicts
            ],
            overlap_groups=[
                OverlapGroupSummary(
                    source_type=g.source_type,
                    source_id=g.source_id,
                    chunk_index=g.chunk_index,
                    sentence_indices=list(g.sentence_indices),
                    window_ids=list(g.window_ids),
                )
                for g in outcome.overlap_groups
            ],
            sources=[
                SourceStanceSummary(
                    source_type=s.source_type,
                    source_id=s.source_id,
                    window_count=s.window_count,
                    overlap_group_count=s.overlap_group_count,
                    entailment_windows=list(s.entailment_windows),
                    contradiction_windows=list(s.contradiction_windows),
                    neutral_windows=list(s.neutral_windows),
                )
                for s in outcome.sources
            ],
        )
