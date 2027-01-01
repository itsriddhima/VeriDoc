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

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import logging
import re
import threading
import time
from typing import Literal

from app.schemas.verification import EvidenceItem, NLILabel, Verdict
from app.schemas.verification_pipeline import (
    AtomicClaimVerificationReport,
    CompoundClaimVerificationReport,
    ConflictSummary,
    DeterministicFindingRecord,
    EvidenceProvenanceRecord,
    OverlapConflictResolutionRecord,
    OverlapGroupSummary,
    PolicyThresholdSummary,
    RejectedEvidenceRecord,
    RelevanceRecord,
    SourceStanceSummary,
    StageLatencyMs,
    VerificationPipelineResponse,
)
from app.services.claim_decomposer import analyze_sentence
from app.services.claim_reasoning import (
    ArithmeticFinding,
    contradiction_guard,
    entailment_guard,
    evaluate_arithmetic_claim,
)
from app.services.claim_relevance import (
    ClaimRelevanceError,
    WindowRelevance,
    assess_windows,
)
from app.services.claim_extraction import ClaimExtractionService
from app.services.embedding_provider import EmbeddingProviderError
from app.services.evidence_retrieval import EvidenceRetrievalService
from app.services.evidence_windowing import (
    EvidenceWindow,
    build_merged_overlap_window,
    build_window_2_windows,
)
from app.services.identifiers import canonical_uuid, canonical_uuid_or_none
from app.services.nli_provider import (
    NLIInputError,
    NLIModelLoadError,
    NLIProvider,
    NLIProviderError,
    SourceIssuerMetadata,
    _validate_source_context_map,
)
from app.services.text_preprocessor import split_sentences
from app.services.vector_store import VectorStoreError
from app.services.verdict_aggregation import (
    AggregationPolicy,
    ClaimAggregationOutcome,
    ConflictScope,
    ReasonCode,
    WindowNLIObservation,
    aggregate_claim_verdict,
    experimental_m16_aggregation_policy,
    legacy_aggregation_policy,
)


logger = logging.getLogger(__name__)

class VerificationPipelineError(Exception):
    """Base exception for verification pipeline failures."""


class ClaimExtractionFailureError(VerificationPipelineError):
    """Raised when claim extraction/decomposition returns invalid or empty output."""


class InvalidVerificationScopeError(VerificationPipelineError):
    """Raised when a document/source scope identifier is malformed."""


class PipelineRelevanceError(VerificationPipelineError):
    """Raised when claim relevance cannot be computed (an execution error, never a verdict)."""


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


def _resolve_scope(
    source_type: str | None,
    source_id: str | None,
    document_id: str | None,
) -> tuple[str | None, str | None, str | None, str | None]:
    """Canonicalise document/source identifiers; return the PDF isolation id.

    Returns ``(source_type, source_id, document_id, isolation_id)`` where
    ``isolation_id`` is the canonical PDF document id every retrieved passage
    must belong to (``None`` when the request is not document-scoped).
    """
    if document_id is not None:
        try:
            document_id = canonical_uuid(document_id)
        except ValueError as exc:
            raise InvalidVerificationScopeError("document_id must be a valid UUID.") from exc
        if source_type not in (None, "pdf"):
            raise InvalidVerificationScopeError(
                "document_id can only be combined with source_type='pdf'."
            )
        if source_id is not None:
            canonical_source = canonical_uuid_or_none(source_id)
            if (canonical_source or source_id) != document_id:
                raise InvalidVerificationScopeError(
                    "document_id and source_id refer to different sources."
                )
            source_id = document_id
        return source_type, source_id, document_id, document_id
    if source_type == "pdf" and source_id is not None:
        canonical_source = canonical_uuid_or_none(source_id)
        if canonical_source is not None:
            return source_type, canonical_source, None, canonical_source
        return source_type, source_id, None, source_id
    return source_type, source_id, None, None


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


def _relevance_record(rel: WindowRelevance | None) -> RelevanceRecord | None:
    if rel is None:
        return None
    return RelevanceRecord(
        reason_code=rel.reason.value,
        coverage=rel.coverage,
        matched_terms=list(rel.matched_terms),
        missing_terms=list(rel.missing_terms),
        dropped_sentence_indices=list(rel.dropped_sentence_indices),
        page_furniture_removed=rel.page_furniture_removed,
    )


def _combine_with_arithmetic(
    outcome: ClaimAggregationOutcome,
    finding: ArithmeticFinding,
    *,
    observations: Sequence[WindowNLIObservation] = (),
    policy: AggregationPolicy | None = None,
) -> tuple[ClaimAggregationOutcome, str]:
    """Merge a deterministic arithmetic finding with the NLI-based outcome.

    Arithmetic is authoritative about *the computation* but not about whether
    a *different* evidence window says something else, so a decisive NLI result
    in the opposite direction from another window produces an unresolved
    conflict (abstention). However, when deterministic arithmetic **disproves**
    an explicit numeric relation (``CONTRADICTED``) on the *exact same*
    grounded window where NLI emitted ``entailment``, the arithmetic proof
    takes precedence because NLI cross-encoders routinely hallucinate
    entailment when both operands appear in the premise. Existing conflicts
    are never overwritten.
    """
    if outcome.reason_code is ReasonCode.CONFLICTING_EVIDENCE:
        return outcome, "ignored_existing_conflict"
    opposite = (
        Verdict.CONTRADICTED if finding.verdict is Verdict.SUPPORTED else Verdict.SUPPORTED
    )
    if outcome.verdict is finding.verdict:
        return outcome, "agrees_with_nli"
    if outcome.verdict is opposite:
        if (
            finding.verdict is Verdict.CONTRADICTED
            and outcome.verdict is Verdict.SUPPORTED
            and observations
            and policy is not None
        ):
            entail_threshold = policy.effective_entailment_threshold
            decisive_entailment_ids = {
                obs.window_id
                for obs in observations
                if obs.nli_result.predicted_label is NLILabel.ENTAILMENT
                and obs.nli_result.scores.entailment >= entail_threshold
            }
            if decisive_entailment_ids and decisive_entailment_ids == {finding.window_id}:
                return (
                    dataclasses.replace(
                        outcome,
                        verdict=Verdict.CONTRADICTED,
                        reason_code=ReasonCode.ARITHMETIC_CONTRADICTION,
                        reason=(
                            finding.reason
                            + " Deterministic arithmetic overrides same-window NLI entailment "
                            "because both operands are grounded in that same evidence window."
                        ),
                    ),
                    "applied_over_same_window_nli",
                )
        return (
            dataclasses.replace(
                outcome,
                verdict=Verdict.INSUFFICIENT_EVIDENCE,
                reason_code=ReasonCode.CONFLICTING_EVIDENCE,
                has_conflict=True,
                reason=(
                    "Deterministic arithmetic and decisive NLI evidence disagree; "
                    "the conflict is unresolved, so no verdict is issued. "
                    + finding.reason
                ),
            ),
            "conflict_with_nli",
        )
    code = (
        ReasonCode.ARITHMETIC_SUPPORT
        if finding.verdict is Verdict.SUPPORTED
        else ReasonCode.ARITHMETIC_CONTRADICTION
    )
    return (
        dataclasses.replace(
            outcome,
            verdict=finding.verdict,
            reason_code=code,
            reason=finding.reason + " Operands are grounded in a relevant evidence window.",
        ),
        "applied",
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
        enable_overlap_conflict_resolution: bool = False,
        source_context_map: Mapping[tuple[str, str], SourceIssuerMetadata] | None = None,
    ) -> None:
        if max_concurrent_verifications < 1:
            raise ValueError("max_concurrent_verifications must be >= 1.")
        self._retrieval_service = retrieval_service
        self._nli_provider = nli_provider
        self._claim_extraction_service = claim_extraction_service or ClaimExtractionService()
        self._window_builder = window_builder
        self._enable_overlap_conflict_resolution = bool(enable_overlap_conflict_resolution)
        self._source_context_map = (
            _validate_source_context_map(source_context_map)
            if source_context_map is not None
            else None
        )
        self._concurrency_semaphore = threading.BoundedSemaphore(max_concurrent_verifications)

    @property
    def enable_overlap_conflict_resolution(self) -> bool:
        """Whether E1-B same-chunk overlap-group conflict resolution is enabled."""
        return self._enable_overlap_conflict_resolution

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
        source_type, source_id, document_id, isolation_id = _resolve_scope(
            source_type, source_id, document_id
        )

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
            analysis = analyze_sentence(sent.text)
            parts = list(analysis.claims)
            if not parts or any(not p or not p.strip() for p in parts):
                raise ClaimExtractionFailureError(
                    "Claim decomposition produced empty or incomplete claim output."
                )
            limitation = analysis.limitation
            decomposed_groups.append(
                (sent.text, sent.start_char, sent.end_char, parts, limitation)
            )
        extraction_ms = (time.perf_counter() - t0) * 1000.0

        retrieval_ms = 0.0
        windowing_ms = 0.0
        relevance_ms = 0.0
        nli_ms = 0.0
        overlap_resolution_nli_ms = 0.0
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

                if isolation_id is not None and any(
                    p.source_type != "pdf" or p.source_id != isolation_id for p in passages
                ):
                    logger.error("Document-scoped retrieval returned foreign evidence.")
                    raise PipelineRetrievalError(
                        "Document-scoped retrieval returned evidence from another source.",
                        error_kind="unexpected",
                    )

                # Stage 3: Evidence window construction (window_2).
                t_win = time.perf_counter()
                windows: list[EvidenceWindow] = []
                window_items: list[EvidenceItem] = []
                parent_items_by_id: dict[str, EvidenceItem] = {}
                for passage in passages:
                    parent_item = EvidenceItem.from_retrieved_passage(passage)
                    parent_items_by_id[parent_item.evidence_id] = parent_item
                    for win in self._window_builder(parent_item):
                        windows.append(win)
                        window_items.append(win.to_evidence_item())
                windowing_ms += (time.perf_counter() - t_win) * 1000.0

                # Stage 3b: Claim-specific relevance gate (fail closed).
                t_rel = time.perf_counter()
                relevance_source_issuer: str | None = None
                if isolation_id is not None and self._source_context_map is not None:
                    meta = self._source_context_map.get(("pdf", isolation_id))
                    if meta is not None and all(
                        w.source_type == "pdf" and w.source_id == isolation_id
                        for w in windows
                    ):
                        relevance_source_issuer = meta.issuer
                try:
                    relevance = assess_windows(
                        claim_text,
                        windows,
                        source_issuer=relevance_source_issuer,
                    )
                except ClaimRelevanceError as exc:
                    logger.error("Claim relevance failed: %s", _sanitize_error_message(exc))
                    raise PipelineRelevanceError(
                        "Evidence relevance computation failed."
                    ) from exc
                except Exception as exc:
                    logger.exception("Unexpected claim relevance failure.")
                    raise PipelineRelevanceError(
                        "Evidence relevance computation failed."
                    ) from exc
                finally:
                    relevance_ms += (time.perf_counter() - t_rel) * 1000.0

                candidate_count = len(windows)
                rejected = [r for r in relevance if not r.relevant]
                relevant = [r for r in relevance if r.relevant]
                relevance_by_window: dict[str, WindowRelevance] = {}
                unique_windows: list[EvidenceWindow] = []
                all_relevant_windows: list[EvidenceWindow] = []
                for r in relevant:
                    nli_win = r.nli_window
                    all_relevant_windows.append(nli_win)
                    if nli_win.window_id in relevance_by_window:
                        continue  # deduplicate NLI call; duplicates are still passed to aggregation
                    relevance_by_window[nli_win.window_id] = r
                    unique_windows.append(nli_win)
                unique_window_items = [w.to_evidence_item() for w in unique_windows]

                # Stage 4: Frozen M1.2 NLI inference (relevant unique windows only).
                observations: list[WindowNLIObservation] = []
                if unique_window_items:
                    t_nli = time.perf_counter()
                    try:
                        nli_results = self._nli_provider.evaluate(
                            claim_text=claim_text,
                            evidence=unique_window_items,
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

                    if len(nli_results) != len(unique_windows):
                        raise PipelineNLIError(
                            f"NLI provider returned {len(nli_results)} results for {len(unique_windows)} windows."
                        )

                    nli_by_window_id = {
                        win.window_id: (item, nli_res)
                        for win, item, nli_res in zip(unique_windows, unique_window_items, nli_results)
                    }
                    for win in all_relevant_windows:
                        item, nli_res = nli_by_window_id[win.window_id]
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
                windows = all_relevant_windows

                # Deterministic guards: NLI entailment is only trusted when the
                # claim's numbers are in the premise and polarity agrees; NLI
                # contradiction is withheld for narrowly identifiable missing-
                # evidence and reporting-period mismatch cases.
                untrusted: dict[str, str] = {}
                untrusted_contradictions: dict[str, str] = {}
                for obs in observations:
                    if obs.nli_result.predicted_label is NLILabel.ENTAILMENT:
                        guard = entailment_guard(claim_text, obs.text)
                        if not guard.trusted and guard.reason_code:
                            untrusted[obs.window_id] = guard.reason_code
                    elif obs.nli_result.predicted_label is NLILabel.CONTRADICTION:
                        cguard = contradiction_guard(claim_text, obs.text)
                        if not cguard.trusted and cguard.reason_code:
                            untrusted_contradictions[obs.window_id] = cguard.reason_code

                # Stage 5: Conflict-aware verdict aggregation.
                t_agg = time.perf_counter()
                outcome = aggregate_claim_verdict(
                    claim_text=claim_text,
                    observations=observations,
                    policy=policy,
                    untrusted_entailment_windows=untrusted,
                    untrusted_contradiction_windows=untrusted_contradictions,
                )
                aggregation_ms += (time.perf_counter() - t_agg) * 1000.0

                overlap_resolutions: list[OverlapConflictResolutionRecord] = []
                merged_from_by_window_id: dict[str, list[str]] = {}
                if (
                    self._enable_overlap_conflict_resolution
                    and outcome.has_conflict
                    and any(
                        c.scope is ConflictScope.WITHIN_OVERLAP_GROUP
                        for c in outcome.conflicts
                    )
                ):
                    t_res = time.perf_counter()
                    (
                        outcome,
                        observations,
                        windows,
                        overlap_resolutions,
                        merged_from_by_window_id,
                        extra_nli_ms,
                    ) = self._resolve_within_overlap_group_conflicts(
                        claim_text=claim_text,
                        outcome=outcome,
                        observations=observations,
                        windows=windows,
                        parent_items_by_id=parent_items_by_id,
                        policy=policy,
                    )
                    res_total_ms = (time.perf_counter() - t_res) * 1000.0
                    overlap_resolution_nli_ms += extra_nli_ms
                    # Record non-NLI overlap resolution overhead separately from
                    # resolution NLI time without clamping away accounting errors.
                    aggregation_ms += res_total_ms - extra_nli_ms

                t_post_agg = time.perf_counter()
                if not observations and rejected:
                    outcome = dataclasses.replace(
                        outcome,
                        reason_code=ReasonCode.NO_RELEVANT_EVIDENCE,
                        reason=(
                            f"{len(rejected)} retrieved evidence window(s) were rejected as "
                            "not relevant to this claim; no evidence remains to evaluate."
                        ),
                    )
                finding: ArithmeticFinding | None = None
                effect = ""
                try:
                    finding = evaluate_arithmetic_claim(
                        claim_text, [(w.window_id, w.text) for w in windows]
                    )
                except Exception:
                    logger.exception("Deterministic arithmetic evaluation failed; abstaining.")
                    finding = None
                if finding is not None:
                    outcome, effect = _combine_with_arithmetic(
                        outcome,
                        finding,
                        observations=observations,
                        policy=policy,
                    )
                aggregation_ms += (time.perf_counter() - t_post_agg) * 1000.0

                atomic_report = self._build_atomic_report(
                    claim_index=global_claim_index,
                    outcome=outcome,
                    observations=observations,
                    windows=windows,
                    relevance_by_window=relevance_by_window,
                    rejected=rejected,
                    candidate_count=candidate_count,
                    overlap_resolutions=overlap_resolutions,
                    merged_from_by_window_id=merged_from_by_window_id,
                    finding=finding,
                    finding_effect=effect,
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
            "extraction_ms=%.2f retrieval_ms=%.2f windowing_ms=%.2f relevance_ms=%.2f "
            "nli_ms=%.2f overlap_resolution_nli_ms=%.2f aggregation_ms=%.2f",
            global_claim_index,
            overall_verdict.value,
            total_ms,
            extraction_ms,
            retrieval_ms,
            windowing_ms,
            relevance_ms,
            nli_ms,
            overlap_resolution_nli_ms,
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
                relevance_ms=round(relevance_ms, 3),
                nli_ms=round(nli_ms, 3),
                overlap_resolution_nli_ms=round(overlap_resolution_nli_ms, 3),
                aggregation_ms=round(aggregation_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    def _resolve_within_overlap_group_conflicts(
        self,
        *,
        claim_text: str,
        outcome: ClaimAggregationOutcome,
        observations: list[WindowNLIObservation],
        windows: list[EvidenceWindow],
        parent_items_by_id: dict[str, EvidenceItem],
        policy: AggregationPolicy,
    ) -> tuple[
        ClaimAggregationOutcome,
        list[WindowNLIObservation],
        list[EvidenceWindow],
        list[OverlapConflictResolutionRecord],
        dict[str, list[str]],
        float,
    ]:
        """Resolve WITHIN_OVERLAP_GROUP conflicts by merging the group's span.

        Cross-chunk (WITHIN_SOURCE) and cross-source (CROSS_SOURCE) conflicts
        are never modified. Any uncertain resolution, untrusted entailment,
        token-limit overflow, or missing provenance abstains by preserving the
        original conflicting windows.
        """
        if not outcome.has_conflict:
            return outcome, observations, windows, [], {}, 0.0

        overlap_conflicts = [
            c
            for c in outcome.conflicts
            if c.scope is ConflictScope.WITHIN_OVERLAP_GROUP
        ]
        if not overlap_conflicts:
            return outcome, observations, windows, [], {}, 0.0

        win_by_id: dict[str, EvidenceWindow] = {}
        duplicate_window_ids: set[str] = set()
        for w in windows:
            existing = win_by_id.get(w.window_id)
            if existing is None:
                win_by_id[w.window_id] = w
            elif existing != w:
                duplicate_window_ids.add(w.window_id)

        stance_by_id = {s.window_id: s for s in outcome.stances}
        resolutions: list[OverlapConflictResolutionRecord] = []
        merged_from_by_window_id: dict[str, list[str]] = {}
        replaced_window_ids: set[str] = set()
        added_observations: list[WindowNLIObservation] = []
        added_windows: list[EvidenceWindow] = []
        extra_nli_ms = 0.0

        for group in outcome.overlap_groups:
            group_wids = list(group.window_ids)
            group_stances = [stance_by_id[wid] for wid in group_wids if wid in stance_by_id]
            group_entail_stances = [
                s for s in group_stances if s.effective_label is NLILabel.ENTAILMENT
            ]
            group_contra_stances = [
                s for s in group_stances if s.effective_label is NLILabel.CONTRADICTION
            ]
            group_entail = [s.window_id for s in group_entail_stances]
            group_contra = [s.window_id for s in group_contra_stances]
            if not group_entail or not group_contra:
                continue

            # Ensure this specific overlap group's disagreement is itself blocking
            # under the active policy, so a non-blocking disagreement in one group
            # is never merged merely because another group triggered has_conflict.
            if policy.min_conflict_probability is not None:
                group_strong_e = any(s.decisive for s in group_entail_stances)
                group_strong_c = any(s.decisive for s in group_contra_stances)
                if group_strong_e and group_strong_c:
                    group_is_blocking = True
                elif group_strong_e or group_strong_c:
                    group_is_blocking = False
                else:
                    group_is_blocking = any(
                        s.label_probability >= policy.min_conflict_probability
                        for s in group_entail_stances
                    ) and any(
                        s.label_probability >= policy.min_conflict_probability
                        for s in group_contra_stances
                    )
                if not group_is_blocking:
                    continue

            if any(wid in duplicate_window_ids for wid in group_wids):
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        status="abstained_missing_provenance",
                        reason=(
                            "Duplicate or inconsistent window_id detected in overlap group; "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue

            group_windows = [win_by_id[wid] for wid in group_wids if wid in win_by_id]
            if len(group_windows) != len(group_wids) or len(group_windows) < 2:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        status="abstained_missing_provenance",
                        reason=(
                            "Missing window objects for overlap group; abstained "
                            "and preserved original conflict."
                        ),
                    )
                )
                continue

            parent_id = group_windows[0].parent_evidence_id
            parent_item = parent_items_by_id.get(parent_id)
            if parent_item is None:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        status="abstained_missing_provenance",
                        reason=(
                            "Missing parent evidence item for overlap group; "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue

            try:
                merged_win = build_merged_overlap_window(
                    parent_evidence=parent_item,
                    group_windows=group_windows,
                    sentence_indices=group.sentence_indices,
                )
            except ValueError as exc:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        status="abstained_missing_provenance",
                        reason=(
                            f"Could not merge overlap group with intact provenance ({exc}); "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue

            merged_item = merged_win.to_evidence_item()
            t_nli = time.perf_counter()
            try:
                merged_results = self._nli_provider.evaluate(
                    claim_text=claim_text,
                    evidence=[merged_item],
                )
            except NLIInputError as exc:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        merged_window_id=merged_win.window_id,
                        merged_sentence_indices=list(merged_win.sentence_indices),
                        status="abstained_token_limit",
                        reason=(
                            f"Merged overlap span exceeded NLI input limits ({exc}); "
                            "truncation is forbidden, so abstained and preserved original conflict."
                        ),
                    )
                )
                continue
            except (NLIModelLoadError, NLIProviderError) as exc:
                logger.error(
                    "NLI inference failed during overlap resolution (%s): %s",
                    type(exc).__name__,
                    _sanitize_error_message(exc),
                )
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        merged_window_id=merged_win.window_id,
                        merged_sentence_indices=list(merged_win.sentence_indices),
                        status="abstained_nli_error",
                        reason=(
                            f"NLI re-evaluation failed during overlap resolution ({type(exc).__name__}); "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue
            except Exception as exc:
                logger.exception(
                    "Unexpected NLI provider failure during overlap resolution (%s).",
                    type(exc).__name__,
                )
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        merged_window_id=merged_win.window_id,
                        merged_sentence_indices=list(merged_win.sentence_indices),
                        status="abstained_nli_error",
                        reason=(
                            f"Unexpected NLI failure during overlap resolution ({type(exc).__name__}); "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue
            finally:
                extra_nli_ms += (time.perf_counter() - t_nli) * 1000.0

            if len(merged_results) != 1:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        merged_window_id=merged_win.window_id,
                        merged_sentence_indices=list(merged_win.sentence_indices),
                        status="abstained_nli_error",
                        reason=(
                            f"NLI provider returned {len(merged_results)} results for 1 merged overlap window; "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue

            merged_nli = merged_results[0]
            label = merged_nli.predicted_label

            if label is NLILabel.CONTRADICTION:
                prob = merged_nli.scores.contradiction
                if prob >= policy.effective_contradiction_threshold:
                    cguard = contradiction_guard(claim_text, merged_win.text)
                    if not cguard.trusted:
                        resolutions.append(
                            OverlapConflictResolutionRecord(
                                source_type=group.source_type,
                                source_id=group.source_id,
                                chunk_index=group.chunk_index,
                                original_window_ids=group_wids,
                                entailment_window_ids=group_entail,
                                contradiction_window_ids=group_contra,
                                merged_window_id=merged_win.window_id,
                                merged_sentence_indices=list(merged_win.sentence_indices),
                                status="abstained_untrusted_contradiction",
                                merged_nli_label=label,
                                merged_nli_scores=merged_nli.scores,
                                reason=(
                                    f"Merged overlapping span contradiction failed deterministic guard "
                                    f"({cguard.reason_code}); abstained and preserved original conflict."
                                ),
                            )
                        )
                        continue
                    status = "resolved_contradiction"
                    reason = (
                        "Merged overlapping sentence span produced a decisive, guarded contradiction; "
                        "preserved genuine same-chunk contradiction."
                    )
                else:
                    resolutions.append(
                        OverlapConflictResolutionRecord(
                            source_type=group.source_type,
                            source_id=group.source_id,
                            chunk_index=group.chunk_index,
                            original_window_ids=group_wids,
                            entailment_window_ids=group_entail,
                            contradiction_window_ids=group_contra,
                            merged_window_id=merged_win.window_id,
                            merged_sentence_indices=list(merged_win.sentence_indices),
                            status="abstained_uncertain",
                            merged_nli_label=label,
                            merged_nli_scores=merged_nli.scores,
                            reason=(
                                "Merged overlapping sentence span produced a non-decisive "
                                "contradiction; abstained and preserved original conflict."
                            ),
                        )
                    )
                    continue
            elif label is NLILabel.ENTAILMENT:
                prob = merged_nli.scores.entailment
                if prob < policy.effective_entailment_threshold:
                    resolutions.append(
                        OverlapConflictResolutionRecord(
                            source_type=group.source_type,
                            source_id=group.source_id,
                            chunk_index=group.chunk_index,
                            original_window_ids=group_wids,
                            entailment_window_ids=group_entail,
                            contradiction_window_ids=group_contra,
                            merged_window_id=merged_win.window_id,
                            merged_sentence_indices=list(merged_win.sentence_indices),
                            status="abstained_uncertain",
                            merged_nli_label=label,
                            merged_nli_scores=merged_nli.scores,
                            reason=(
                                "Merged overlapping sentence span produced a non-decisive "
                                "entailment; abstained and preserved original conflict."
                            ),
                        )
                    )
                    continue
                guard = entailment_guard(claim_text, merged_win.text)
                if not guard.trusted:
                    resolutions.append(
                        OverlapConflictResolutionRecord(
                            source_type=group.source_type,
                            source_id=group.source_id,
                            chunk_index=group.chunk_index,
                            original_window_ids=group_wids,
                            entailment_window_ids=group_entail,
                            contradiction_window_ids=group_contra,
                            merged_window_id=merged_win.window_id,
                            merged_sentence_indices=list(merged_win.sentence_indices),
                            status="abstained_untrusted_entailment",
                            merged_nli_label=label,
                            merged_nli_scores=merged_nli.scores,
                            reason=(
                                f"Merged overlapping span entailment failed deterministic guard "
                                f"({guard.reason_code}); abstained and preserved original conflict."
                            ),
                        )
                    )
                    continue
                status = "resolved_entailment"
                reason = (
                    "Merged overlapping sentence span resolved split-window conflict "
                    "into a decisive, guarded entailment."
                )
            else:
                resolutions.append(
                    OverlapConflictResolutionRecord(
                        source_type=group.source_type,
                        source_id=group.source_id,
                        chunk_index=group.chunk_index,
                        original_window_ids=group_wids,
                        entailment_window_ids=group_entail,
                        contradiction_window_ids=group_contra,
                        merged_window_id=merged_win.window_id,
                        merged_sentence_indices=list(merged_win.sentence_indices),
                        status="abstained_uncertain",
                        merged_nli_label=label,
                        merged_nli_scores=merged_nli.scores,
                        reason=(
                            "Merged overlapping sentence span was neutral/uncertain; "
                            "abstained and preserved original conflict."
                        ),
                    )
                )
                continue

            for wid in group_wids:
                replaced_window_ids.add(wid)
                stance = stance_by_id.get(wid)
                if stance is not None:
                    replaced_window_ids.update(stance.duplicate_window_ids)

            merged_from_by_window_id[merged_win.window_id] = list(group_wids)
            added_windows.append(merged_win)
            added_observations.append(
                WindowNLIObservation(
                    window_id=merged_win.window_id,
                    parent_evidence_id=merged_win.parent_evidence_id,
                    source_type=merged_win.source_type,
                    source_id=merged_win.source_id,
                    chunk_index=merged_win.chunk_index,
                    sentence_indices=merged_win.sentence_indices,
                    text=merged_win.text,
                    nli_result=merged_nli,
                    evidence=merged_item,
                )
            )
            resolutions.append(
                OverlapConflictResolutionRecord(
                    source_type=group.source_type,
                    source_id=group.source_id,
                    chunk_index=group.chunk_index,
                    original_window_ids=group_wids,
                    entailment_window_ids=group_entail,
                    contradiction_window_ids=group_contra,
                    merged_window_id=merged_win.window_id,
                    merged_sentence_indices=list(merged_win.sentence_indices),
                    status=status,
                    merged_nli_label=label,
                    merged_nli_scores=merged_nli.scores,
                    reason=reason,
                )
            )

        if not added_observations:
            return outcome, observations, windows, resolutions, merged_from_by_window_id, extra_nli_ms

        updated_observations = [
            obs for obs in observations if obs.window_id not in replaced_window_ids
        ] + added_observations
        updated_windows = [
            win for win in windows if win.window_id not in replaced_window_ids
        ] + added_windows

        untrusted: dict[str, str] = {}
        untrusted_contradictions: dict[str, str] = {}
        for obs in updated_observations:
            if obs.nli_result.predicted_label is NLILabel.ENTAILMENT:
                guard = entailment_guard(claim_text, obs.text)
                if not guard.trusted and guard.reason_code:
                    untrusted[obs.window_id] = guard.reason_code
            elif obs.nli_result.predicted_label is NLILabel.CONTRADICTION:
                cguard = contradiction_guard(claim_text, obs.text)
                if not cguard.trusted and cguard.reason_code:
                    untrusted_contradictions[obs.window_id] = cguard.reason_code

        updated_outcome = aggregate_claim_verdict(
            claim_text=claim_text,
            observations=updated_observations,
            policy=policy,
            untrusted_entailment_windows=untrusted,
            untrusted_contradiction_windows=untrusted_contradictions,
        )
        return (
            updated_outcome,
            updated_observations,
            updated_windows,
            resolutions,
            merged_from_by_window_id,
            extra_nli_ms,
        )

    @staticmethod
    def _build_atomic_report(
        *,
        claim_index: int,
        outcome: ClaimAggregationOutcome,
        observations: Sequence[WindowNLIObservation],
        windows: Sequence[EvidenceWindow],
        relevance_by_window: dict[str, WindowRelevance] | None = None,
        rejected: Sequence[WindowRelevance] = (),
        candidate_count: int | None = None,
        overlap_resolutions: Sequence[OverlapConflictResolutionRecord] = (),
        merged_from_by_window_id: dict[str, list[str]] | None = None,
        finding: ArithmeticFinding | None = None,
        finding_effect: str = "",
    ) -> AtomicClaimVerificationReport:
        relevance_by_window = relevance_by_window or {}
        merged_from_by_window_id = merged_from_by_window_id or {}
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
                    merged_from_window_ids=list(
                        merged_from_by_window_id.get(stance.window_id, [])
                    ),
                    source_window_id=(
                        relevance_by_window[stance.window_id].window.window_id
                        if stance.window_id in relevance_by_window
                        and relevance_by_window[stance.window_id].window.window_id
                        != stance.window_id
                        else None
                    ),
                    relevance=_relevance_record(relevance_by_window.get(stance.window_id)),
                    entailment_withheld_reason=stance.entailment_withheld_reason,
                    contradiction_withheld_reason=stance.contradiction_withheld_reason,
                )
            )

        rejected_records = [
            RejectedEvidenceRecord(
                window_id=r.window.window_id,
                parent_evidence_id=r.window.parent_evidence_id,
                source_type=r.window.source_type,
                source_id=r.window.source_id,
                chunk_index=r.window.chunk_index,
                sentence_indices=list(r.window.sentence_indices),
                retrieval_score=r.window.retrieval_score,
                text=r.window.text,
                locator_type=r.window.locator_type,
                locator=dict(r.window.locator) if r.window.locator else None,
                reason_code=r.reason.value,
                coverage=r.coverage,
                matched_terms=list(r.matched_terms),
                missing_terms=list(r.missing_terms),
            )
            for r in rejected
        ]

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
            candidate_windows=candidate_count if candidate_count is not None else len(windows),
            relevant_windows=len(windows),
            rejected_evidence=rejected_records,
            overlap_resolutions=list(overlap_resolutions),
            deterministic_finding=(
                DeterministicFindingRecord(
                    kind=finding.kind,
                    verdict=finding.verdict,
                    expression=finding.expression,
                    window_id=finding.window_id,
                    reason=finding.reason,
                    effect=finding_effect,
                )
                if finding is not None
                else None
            ),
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
