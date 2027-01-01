"""Deterministic, conflict-aware claim-level verdict aggregation (M1.6).

Pure policy layer. It performs no model loading, no inference, no retrieval and
no I/O. It consumes already-computed NLI results for evidence windows and
produces a claim-level outcome using the frozen ``Verdict`` enum.

A verdict expresses consistency with the *selected evidence*, not real-world
truth. NLI probabilities are model outputs, not source reliability.

Policy (``AggregationPolicy`` defaults; provisional and NOT calibrated):

1. Input validation failures raise ``AggregationInputError``; provider failures
   raise ``AggregationExecutionError``. Neither is ever turned into a verdict.
2. No observations -> ``INSUFFICIENT_EVIDENCE`` (``NO_EVIDENCE``).
3. Exact duplicate windows (same source and whitespace-normalized text) are
   collapsed. Windows of one source/chunk that share a sentence index form one
   *overlap group*. Support is counted per independent *source*
   (``source_type`` + ``source_id``), never per window, group or chunk.
4. Each window's stance is its ``predicted_label``. A stance is *decisive* only
   if its probability is >= ``min_decisive_probability``. Neutral windows never
   veto a stance.
5. Any entailment stance together with any contradiction stance (decisive or
   not, any window, any source) is a conflict -> ``INSUFFICIENT_EVIDENCE``
   with ``has_conflict=True`` and the conflicting windows preserved.
6. Entailment only: ``SUPPORTED`` iff at least ``min_supporting_sources``
   independent sources hold a decisive entailment; else insufficient.
7. Contradiction only: ``CONTRADICTED`` iff at least one decisive contradiction;
   else insufficient.
8. Otherwise (neutral only) -> ``INSUFFICIENT_EVIDENCE``.

Max-entailment pooling is never used. Limitations are listed in the M1.6 report:
overlap detection uses sentence indices within one chunk only, and distinct
``source_id`` values are assumed independent even if they mirror each other.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
import math
import re
from typing import Any

from pydantic import ValidationError

from app.schemas.verification import (
    ClaimVerificationResult,
    EvidenceItem,
    NLILabel,
    NLIResult,
    Verdict,
)


class VerdictAggregationError(Exception):
    """Base class for aggregation failures (never converted into verdicts)."""


class AggregationInputError(VerdictAggregationError):
    """Malformed claim, observations or policy."""


class AggregationExecutionError(VerdictAggregationError):
    """An upstream NLI/provider failure was reported; no verdict can be made."""


class ReasonCode(StrEnum):
    NO_EVIDENCE = "NO_EVIDENCE"
    SUPPORTED_BY_ENTAILMENT = "SUPPORTED_BY_ENTAILMENT"
    CONTRADICTED_BY_EVIDENCE = "CONTRADICTED_BY_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    WEAK_ENTAILMENT_ONLY = "WEAK_ENTAILMENT_ONLY"
    WEAK_CONTRADICTION_ONLY = "WEAK_CONTRADICTION_ONLY"
    INSUFFICIENT_SUPPORTING_SOURCES = "INSUFFICIENT_SUPPORTING_SOURCES"
    NEUTRAL_ONLY = "NEUTRAL_ONLY"
    # Retrieval returned candidates but every one was rejected by the claim
    # relevance gate. Distinct from NO_EVIDENCE (nothing retrieved) and from
    # execution errors (which raise and never become verdicts).
    NO_RELEVANT_EVIDENCE = "NO_RELEVANT_EVIDENCE"
    # Entailment was predicted but withheld by a deterministic guard (ungrounded
    # numbers or negation mismatch), so it cannot support the claim.
    ENTAILMENT_NOT_TRUSTED = "ENTAILMENT_NOT_TRUSTED"
    # Contradiction was predicted but withheld by a deterministic guard (missing
    # aggregate, partial evidence, or reporting-period mismatch), so it cannot
    # contradict the claim.
    CONTRADICTION_NOT_TRUSTED = "CONTRADICTION_NOT_TRUSTED"
    # Deterministic arithmetic over quantities grounded in the evidence.
    ARITHMETIC_SUPPORT = "ARITHMETIC_SUPPORT"
    ARITHMETIC_CONTRADICTION = "ARITHMETIC_CONTRADICTION"


class ConflictScope(StrEnum):
    WITHIN_OVERLAP_GROUP = "within_overlap_group"
    WITHIN_SOURCE = "within_source"
    CROSS_SOURCE = "cross_source"


@dataclass(frozen=True)
class AggregationPolicy:
    """Explicit policy parameters. Defaults are structural, not calibrated.

    ``min_decisive_probability=0.5`` only requires the predicted label to hold
    a majority of probability mass; it was not tuned on any dataset.

    Optional per-stance experimental parameters (``min_entailment_probability``,
    ``min_contradiction_probability``, ``min_conflict_probability``) are NOT
    calibrated or production-approved.
    """

    min_decisive_probability: float = 0.5
    min_supporting_sources: int = 1
    min_entailment_probability: float | None = None
    min_contradiction_probability: float | None = None
    min_conflict_probability: float | None = None
    policy_name: str = "legacy"

    def __post_init__(self) -> None:
        self._validate_prob("min_decisive_probability", self.min_decisive_probability)
        if self.min_entailment_probability is not None:
            self._validate_prob("min_entailment_probability", self.min_entailment_probability)
        if self.min_contradiction_probability is not None:
            self._validate_prob("min_contradiction_probability", self.min_contradiction_probability)
        if self.min_conflict_probability is not None:
            self._validate_prob("min_conflict_probability", self.min_conflict_probability)
        n = self.min_supporting_sources
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise AggregationInputError("min_supporting_sources must be an integer >= 1.")

    @staticmethod
    def _validate_prob(name: str, value: Any) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise AggregationInputError(f"{name} must be a finite number.")
        if not 0.0 <= value <= 1.0:
            raise AggregationInputError(f"{name} must be in [0, 1].")

    @property
    def effective_entailment_threshold(self) -> float:
        return (
            self.min_entailment_probability
            if self.min_entailment_probability is not None
            else self.min_decisive_probability
        )

    @property
    def effective_contradiction_threshold(self) -> float:
        return (
            self.min_contradiction_probability
            if self.min_contradiction_probability is not None
            else self.min_decisive_probability
        )


def legacy_aggregation_policy() -> AggregationPolicy:
    """Legacy M1.6 baseline policy for comparison (not calibrated)."""
    return AggregationPolicy(
        min_decisive_probability=0.5,
        min_supporting_sources=1,
        policy_name="legacy",
    )


def experimental_m16_aggregation_policy(
    *,
    min_entailment_probability: float = 0.80,
    min_contradiction_probability: float = 0.75,
    min_conflict_probability: float = 0.60,
    min_supporting_sources: int = 1,
) -> AggregationPolicy:
    """Experimental M1.6.2/M1.6.3 candidate policy (NOT calibrated or production-approved)."""
    return AggregationPolicy(
        min_decisive_probability=0.5,
        min_supporting_sources=min_supporting_sources,
        min_entailment_probability=min_entailment_probability,
        min_contradiction_probability=min_contradiction_probability,
        min_conflict_probability=min_conflict_probability,
        policy_name="experimental_m1_6",
    )


@dataclass(frozen=True)
class WindowNLIObservation:
    """One NLI result for one evidence window, with full provenance.

    ``evidence`` is optional; it is only needed by
    ``to_claim_verification_result``.
    """

    window_id: str
    parent_evidence_id: str
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: tuple[int, ...]
    text: str
    nli_result: NLIResult
    evidence: EvidenceItem | None = None


@dataclass(frozen=True)
class WindowStance:
    window_id: str
    parent_evidence_id: str
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: tuple[int, ...]
    label: NLILabel
    label_probability: float
    decisive: bool
    nli_evidence_id: str
    model_id: str
    model_revision: str
    duplicate_window_ids: tuple[str, ...] = ()
    # Set when a deterministic guard withheld trust in a predicted entailment.
    # A vetoed window is treated as non-informative (neutral) for the verdict
    # but keeps its raw NLI label for provenance.
    entailment_withheld_reason: str | None = None
    # Set when a deterministic guard withheld trust in a predicted contradiction.
    # Treated as non-informative (neutral) for aggregation while keeping its raw
    # NLI label, scores, and provenance.
    contradiction_withheld_reason: str | None = None

    @property
    def effective_label(self) -> NLILabel:
        if (
            self.entailment_withheld_reason is not None
            or self.contradiction_withheld_reason is not None
        ):
            return NLILabel.NEUTRAL
        return self.label


@dataclass(frozen=True)
class OverlapGroup:
    source_type: str
    source_id: str
    chunk_index: int
    sentence_indices: tuple[int, ...]
    window_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceSummary:
    source_type: str
    source_id: str
    window_count: int
    overlap_group_count: int
    entailment_windows: tuple[str, ...]
    contradiction_windows: tuple[str, ...]
    neutral_windows: tuple[str, ...]


@dataclass(frozen=True)
class ConflictRecord:
    scope: ConflictScope
    entailment_windows: tuple[str, ...]
    contradiction_windows: tuple[str, ...]
    source_keys: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class ClaimAggregationOutcome:
    claim_text: str
    verdict: Verdict
    reason_code: ReasonCode
    reason: str
    has_conflict: bool
    conflicts: tuple[ConflictRecord, ...]
    decisive_windows: tuple[WindowStance, ...]
    stances: tuple[WindowStance, ...]
    overlap_groups: tuple[OverlapGroup, ...]
    sources: tuple[SourceSummary, ...]
    independent_supporting_sources: int
    duplicates_collapsed: int
    policy: AggregationPolicy
    has_disagreement: bool = False


_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _check_id(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise AggregationInputError(f"{name} must be a non-empty string without edge whitespace.")


def _validate_observation(obs: Any) -> WindowNLIObservation:
    if not isinstance(obs, WindowNLIObservation):
        raise AggregationInputError(
            f"Expected WindowNLIObservation, got {type(obs).__name__}."
        )
    for name in ("window_id", "parent_evidence_id", "source_type", "source_id"):
        _check_id(getattr(obs, name), name)
    if not isinstance(obs.text, str) or not obs.text.strip():
        raise AggregationInputError("text must be a non-empty string.")
    ci = obs.chunk_index
    if isinstance(ci, bool) or not isinstance(ci, int) or ci < 0:
        raise AggregationInputError("chunk_index must be an integer >= 0.")
    si = obs.sentence_indices
    if (
        not isinstance(si, tuple)
        or not si
        or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in si)
        or any(b <= a for a, b in zip(si, si[1:]))
    ):
        raise AggregationInputError(
            "sentence_indices must be a non-empty, strictly increasing tuple of ints >= 0."
        )
    if not isinstance(obs.nli_result, NLIResult):
        raise AggregationInputError("nli_result must be an NLIResult.")
    # Re-validate: guards against objects built with model_construct().
    try:
        NLIResult.model_validate(obs.nli_result.model_dump())
    except ValidationError as exc:
        raise AggregationInputError(f"Malformed NLIResult for window {obs.window_id!r}.") from exc
    if obs.evidence is not None and not isinstance(obs.evidence, EvidenceItem):
        raise AggregationInputError("evidence must be an EvidenceItem or None.")
    return obs


def _label_probability(result: NLIResult) -> float:
    s = result.scores
    return {
        NLILabel.ENTAILMENT: s.entailment,
        NLILabel.CONTRADICTION: s.contradiction,
        NLILabel.NEUTRAL: s.neutral,
    }[result.predicted_label]


def _sort_key(o: WindowNLIObservation) -> tuple[Any, ...]:
    return (o.source_type, o.source_id, o.chunk_index, o.sentence_indices, o.window_id)


def _collapse_duplicates(
    observations: Sequence[WindowNLIObservation],
) -> tuple[list[tuple[WindowNLIObservation, tuple[str, ...]]], int]:
    """Collapse exact duplicates (same source + normalized text) deterministically."""
    by_window: dict[str, WindowNLIObservation] = {}
    for o in observations:
        prior = by_window.get(o.window_id)
        if prior is not None and (
            prior.nli_result != o.nli_result
            or prior.source_id != o.source_id
            or prior.source_type != o.source_type
            or _norm(prior.text) != _norm(o.text)
        ):
            raise AggregationInputError(
                f"window_id {o.window_id!r} appears with inconsistent content."
            )
        by_window.setdefault(o.window_id, o)

    kept: dict[tuple[str, str, str], WindowNLIObservation] = {}
    dups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    collapsed = len(observations) - len(by_window)
    for o in sorted(by_window.values(), key=_sort_key):
        key = (o.source_type, o.source_id, _norm(o.text))
        first = kept.get(key)
        if first is None:
            kept[key] = o
            continue
        if first.nli_result.predicted_label != o.nli_result.predicted_label:
            raise AggregationInputError(
                f"Identical text in source {o.source_id!r} has inconsistent NLI labels "
                f"({first.window_id!r} vs {o.window_id!r})."
            )
        dups[key].append(o.window_id)
        collapsed += 1
    ordered = [(o, tuple(dups[k])) for k, o in kept.items()]
    ordered.sort(key=lambda pair: _sort_key(pair[0]))
    return ordered, collapsed


def _overlap_groups(stances: Sequence[WindowStance]) -> tuple[OverlapGroup, ...]:
    by_chunk: dict[tuple[str, str, int], list[WindowStance]] = defaultdict(list)
    for s in stances:
        by_chunk[(s.source_type, s.source_id, s.chunk_index)].append(s)
    groups: list[OverlapGroup] = []
    for (stype, sid, chunk), members in sorted(by_chunk.items()):
        members.sort(key=lambda s: (s.sentence_indices, s.window_id))
        current: list[WindowStance] = []
        covered: set[int] = set()
        for m in members:
            if current and covered.isdisjoint(m.sentence_indices):
                groups.append(_make_group(stype, sid, chunk, current))
                current, covered = [], set()
            current.append(m)
            covered.update(m.sentence_indices)
        if current:
            groups.append(_make_group(stype, sid, chunk, current))
    return tuple(groups)


def _make_group(stype: str, sid: str, chunk: int, members: list[WindowStance]) -> OverlapGroup:
    indices = sorted({i for m in members for i in m.sentence_indices})
    return OverlapGroup(
        source_type=stype,
        source_id=sid,
        chunk_index=chunk,
        sentence_indices=tuple(indices),
        window_ids=tuple(m.window_id for m in members),
    )


def _conflicts(
    entail: Sequence[WindowStance],
    contra: Sequence[WindowStance],
    groups: Sequence[OverlapGroup],
) -> tuple[ConflictRecord, ...]:
    if not entail or not contra:
        return ()
    group_of = {w: i for i, g in enumerate(groups) for w in g.window_ids}
    records: list[ConflictRecord] = []
    for scope, same in (
        (ConflictScope.WITHIN_OVERLAP_GROUP, lambda e, c: group_of[e.window_id] == group_of[c.window_id]),
        (
            ConflictScope.WITHIN_SOURCE,
            lambda e, c: (e.source_type, e.source_id) == (c.source_type, c.source_id)
            and group_of[e.window_id] != group_of[c.window_id],
        ),
        (
            ConflictScope.CROSS_SOURCE,
            lambda e, c: (e.source_type, e.source_id) != (c.source_type, c.source_id),
        ),
    ):
        e_ids: set[str] = set()
        c_ids: set[str] = set()
        keys: set[tuple[str, str]] = set()
        for e in entail:
            for c in contra:
                if same(e, c):
                    e_ids.add(e.window_id)
                    c_ids.add(c.window_id)
                    keys.update(
                        {(e.source_type, e.source_id), (c.source_type, c.source_id)}
                    )
        if e_ids:
            records.append(
                ConflictRecord(scope, tuple(sorted(e_ids)), tuple(sorted(c_ids)), tuple(sorted(keys)))
            )
    return tuple(records)


def aggregate_claim_verdict(
    claim_text: str,
    observations: Sequence[WindowNLIObservation],
    *,
    provider_errors: Sequence[BaseException] = (),
    policy: AggregationPolicy | None = None,
    untrusted_entailment_windows: Mapping[str, str] | None = None,
    untrusted_contradiction_windows: Mapping[str, str] | None = None,
) -> ClaimAggregationOutcome:
    """Aggregate window-level NLI observations into one claim-level outcome.

    ``untrusted_entailment_windows`` maps window ids to the reason a
    deterministic guard withheld trust in an ``entailment`` prediction; those
    windows can neither support the claim nor create a conflict.

    ``untrusted_contradiction_windows`` maps window ids to the reason a
    deterministic guard withheld trust in a ``contradiction`` prediction; those
    windows behave as neutral for aggregation while preserving raw NLI scores
    and provenance.

    Raises ``AggregationExecutionError`` if ``provider_errors`` is non-empty and
    ``AggregationInputError`` for malformed input. Deterministic and
    independent of input ordering.
    """
    policy = policy or AggregationPolicy()
    if not isinstance(claim_text, str) or not claim_text.strip():
        raise AggregationInputError("claim_text must be a non-empty string.")
    if provider_errors:
        raise AggregationExecutionError(
            f"{len(provider_errors)} NLI execution failure(s) reported; "
            "no verdict can be produced."
        ) from provider_errors[0]
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise AggregationInputError("observations must be a sequence.")

    valid = [_validate_observation(o) for o in observations]
    if not valid:
        return ClaimAggregationOutcome(
            claim_text=claim_text,
            verdict=Verdict.INSUFFICIENT_EVIDENCE,
            reason_code=ReasonCode.NO_EVIDENCE,
            reason="No evidence was retrieved for this claim.",
            has_conflict=False,
            conflicts=(),
            decisive_windows=(),
            stances=(),
            overlap_groups=(),
            sources=(),
            independent_supporting_sources=0,
            duplicates_collapsed=0,
            policy=policy,
        )

    def _is_decisive(label: NLILabel, prob: float) -> bool:
        if label is NLILabel.ENTAILMENT:
            return prob >= policy.effective_entailment_threshold
        if label is NLILabel.CONTRADICTION:
            return prob >= policy.effective_contradiction_threshold
        return prob >= policy.min_decisive_probability

    withheld = dict(untrusted_entailment_windows or {})
    withheld_contra = dict(untrusted_contradiction_windows or {})
    unique, collapsed = _collapse_duplicates(valid)
    stances = tuple(
        WindowStance(
            window_id=o.window_id,
            parent_evidence_id=o.parent_evidence_id,
            source_type=o.source_type,
            source_id=o.source_id,
            chunk_index=o.chunk_index,
            sentence_indices=o.sentence_indices,
            label=o.nli_result.predicted_label,
            label_probability=_label_probability(o.nli_result),
            decisive=(
                (
                    withheld.get(o.window_id) is None
                    or o.nli_result.predicted_label is not NLILabel.ENTAILMENT
                )
                and (
                    withheld_contra.get(o.window_id) is None
                    or o.nli_result.predicted_label is not NLILabel.CONTRADICTION
                )
            )
            and _is_decisive(
                o.nli_result.predicted_label,
                _label_probability(o.nli_result),
            ),
            nli_evidence_id=o.nli_result.evidence_id,
            model_id=o.nli_result.model_id,
            model_revision=o.nli_result.model_revision,
            duplicate_window_ids=dups,
            entailment_withheld_reason=(
                withheld.get(o.window_id)
                if o.nli_result.predicted_label is NLILabel.ENTAILMENT
                else None
            ),
            contradiction_withheld_reason=(
                withheld_contra.get(o.window_id)
                if o.nli_result.predicted_label is NLILabel.CONTRADICTION
                else None
            ),
        )
        for o, dups in unique
    )
    groups = _overlap_groups(stances)
    entail = [s for s in stances if s.effective_label is NLILabel.ENTAILMENT]
    contra = [s for s in stances if s.effective_label is NLILabel.CONTRADICTION]
    withheld_stances = [s for s in stances if s.entailment_withheld_reason is not None]
    withheld_contra_stances = [
        s for s in stances if s.contradiction_withheld_reason is not None
    ]
    sources = _summarize_sources(stances, groups)
    conflicts = _conflicts(entail, contra, groups)
    has_disagreement = bool(conflicts)

    strong_e = [s for s in entail if s.decisive]
    strong_c = [s for s in contra if s.decisive]
    support_sources = {(s.source_type, s.source_id) for s in strong_e}

    if policy.min_conflict_probability is None:
        blocking_conflict = has_disagreement
    elif strong_e and strong_c:
        # Genuine decisive opposing evidence always triggers conflict handling,
        # even if min_conflict_probability were set above a decisive threshold.
        blocking_conflict = True
    elif strong_e or strong_c:
        # Non-decisive opposing signals must not overturn decisive evidence.
        # They are preserved in has_disagreement, conflicts, and stances.
        blocking_conflict = False
    else:
        # Neither side is decisive: keep blocking conflict detection when both
        # sides reach min_conflict_probability.
        conflict_e = [
            s for s in entail if s.label_probability >= policy.min_conflict_probability
        ]
        conflict_c = [
            s for s in contra if s.label_probability >= policy.min_conflict_probability
        ]
        blocking_conflict = bool(conflict_e and conflict_c)

    if blocking_conflict:
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.CONFLICTING_EVIDENCE
        decisive: tuple[WindowStance, ...] = tuple(entail + contra)
        reason = (
            "Entailing and contradicting evidence both exist; the conflict is "
            "unresolved, so no verdict is issued."
        )
    elif strong_e:
        # Any opposing contradiction here is non-decisive; preserve it via
        # has_disagreement/conflicts without downgrading a decisive entailment.
        decisive = tuple(strong_e)
        if len(support_sources) < policy.min_supporting_sources:
            verdict, code = (
                Verdict.INSUFFICIENT_EVIDENCE,
                ReasonCode.INSUFFICIENT_SUPPORTING_SOURCES,
            )
            reason = (
                f"{len(support_sources)} independent supporting source(s); "
                f"{policy.min_supporting_sources} required."
            )
        else:
            verdict, code = Verdict.SUPPORTED, ReasonCode.SUPPORTED_BY_ENTAILMENT
            if has_disagreement:
                reason = (
                    f"Entailment from {len(support_sources)} independent source(s); "
                    "non-decisive contradicting evidence was preserved as disagreement."
                )
            else:
                reason = (
                    f"Entailment from {len(support_sources)} independent source(s) "
                    "with no contradicting evidence in the selected evidence."
                )
    elif strong_c:
        # Any opposing entailment here is non-decisive; preserve it via
        # has_disagreement/conflicts without downgrading a decisive contradiction.
        decisive = tuple(strong_c)
        verdict, code = Verdict.CONTRADICTED, ReasonCode.CONTRADICTED_BY_EVIDENCE
        if has_disagreement:
            reason = (
                "Decisive contradiction in the selected evidence; "
                "non-decisive entailing evidence was preserved as disagreement."
            )
        else:
            reason = "Contradiction in the selected evidence with no entailing evidence."
    elif has_disagreement:
        # Disagreement exists below the blocking conflict threshold and neither
        # side is decisive: do NOT silently discard weak contradictory observations.
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.CONFLICTING_EVIDENCE
        decisive = tuple(entail + contra)
        reason = (
            "Evidence disagreement was observed below the blocking conflict "
            "threshold; weak contradictory observations are preserved."
        )
    elif entail and not contra:
        decisive = ()
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.WEAK_ENTAILMENT_ONLY
        reason = "Entailment was predicted only below the decisive probability."
    elif contra and not entail:
        decisive = ()
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.WEAK_CONTRADICTION_ONLY
        reason = "Contradiction was predicted only below the decisive probability."
    elif withheld_stances:
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.ENTAILMENT_NOT_TRUSTED
        decisive = ()
        reason = (
            "Entailment was predicted but withheld by a deterministic guard "
            f"({withheld_stances[0].entailment_withheld_reason}); "
            "no trusted support remains."
        )
    elif withheld_contra_stances:
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.CONTRADICTION_NOT_TRUSTED
        decisive = ()
        reason = (
            "Contradiction was predicted but withheld by a deterministic guard "
            f"({withheld_contra_stances[0].contradiction_withheld_reason}); "
            "no trusted contradiction remains."
        )
    else:
        verdict, code = Verdict.INSUFFICIENT_EVIDENCE, ReasonCode.NEUTRAL_ONLY
        decisive = ()
        reason = "All retrieved evidence was neutral toward the claim."

    return ClaimAggregationOutcome(
        claim_text=claim_text,
        verdict=verdict,
        reason_code=code,
        reason=reason,
        has_conflict=blocking_conflict,
        conflicts=conflicts,
        decisive_windows=decisive,
        stances=stances,
        overlap_groups=groups,
        sources=sources,
        independent_supporting_sources=len(support_sources),
        duplicates_collapsed=collapsed,
        policy=policy,
        has_disagreement=has_disagreement,
    )


def _summarize_sources(
    stances: Sequence[WindowStance], groups: Sequence[OverlapGroup]
) -> tuple[SourceSummary, ...]:
    by_source: dict[tuple[str, str], list[WindowStance]] = defaultdict(list)
    for s in stances:
        by_source[(s.source_type, s.source_id)].append(s)
    out: list[SourceSummary] = []
    for (stype, sid), items in sorted(by_source.items()):
        out.append(
            SourceSummary(
                source_type=stype,
                source_id=sid,
                window_count=len(items),
                overlap_group_count=sum(
                    1 for g in groups if (g.source_type, g.source_id) == (stype, sid)
                ),
                entailment_windows=tuple(
                    s.window_id
                    for s in items
                    if s.effective_label is NLILabel.ENTAILMENT
                ),
                contradiction_windows=tuple(
                    s.window_id
                    for s in items
                    if s.effective_label is NLILabel.CONTRADICTION
                ),
                neutral_windows=tuple(
                    s.window_id for s in items if s.effective_label is NLILabel.NEUTRAL
                ),
            )
        )
    return tuple(out)


def to_claim_verification_result(
    outcome: ClaimAggregationOutcome,
    observations: Sequence[WindowNLIObservation],
) -> ClaimVerificationResult:
    """Map an outcome onto the frozen ``ClaimVerificationResult`` contract.

    Requires every observation to carry its window ``EvidenceItem`` whose
    ``evidence_id`` equals the ``NLIResult.evidence_id``. Collapsed duplicate
    windows are omitted so the one-NLI-result-per-evidence rule holds.
    """
    kept_ids = {s.window_id for s in outcome.stances}
    by_window = {o.window_id: o for o in observations if o.window_id in kept_ids}
    items: list[EvidenceItem] = []
    results: list[NLIResult] = []
    for stance in outcome.stances:
        obs = by_window.get(stance.window_id)
        if obs is None or obs.evidence is None:
            raise AggregationInputError(
                f"Window {stance.window_id!r} lacks an EvidenceItem for the result mapping."
            )
        items.append(obs.evidence)
        results.append(obs.nli_result)
    try:
        return ClaimVerificationResult(
            claim_text=outcome.claim_text,
            verdict=outcome.verdict,
            evidence=tuple(items),
            nli_results=tuple(results),
            has_conflicting_evidence=outcome.has_conflict,
            reason=outcome.reason,
        )
    except ValidationError as exc:
        raise AggregationInputError("Observations violate ClaimVerificationResult rules.") from exc
