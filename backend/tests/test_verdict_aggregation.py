"""Tests for the M1.6 verdict aggregation engine (no model, no I/O)."""

from __future__ import annotations

import random

import pytest

from app.schemas.verification import (
    ClaimVerificationResult,
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
)
from app.services.vector_store import RetrievedPassage
from app.services.verdict_aggregation import (
    AggregationExecutionError,
    AggregationInputError,
    AggregationPolicy,
    ConflictScope,
    ReasonCode,
    WindowNLIObservation,
    aggregate_claim_verdict,
    experimental_m16_aggregation_policy,
    to_claim_verification_result,
)

CLAIM = "The bridge opened in 1932."
_DIST = {
    "e": NLIScores(entailment=0.9, contradiction=0.05, neutral=0.05),
    "c": NLIScores(entailment=0.05, contradiction=0.9, neutral=0.05),
    "n": NLIScores(entailment=0.05, contradiction=0.05, neutral=0.9),
    "we": NLIScores(entailment=0.4, contradiction=0.3, neutral=0.3),
    "wc": NLIScores(entailment=0.3, contradiction=0.4, neutral=0.3),
}
_LABEL = {
    "e": NLILabel.ENTAILMENT,
    "we": NLILabel.ENTAILMENT,
    "c": NLILabel.CONTRADICTION,
    "wc": NLILabel.CONTRADICTION,
    "n": NLILabel.NEUTRAL,
}


def obs(
    kind: str,
    *,
    source: str = "doc-a",
    chunk: int = 0,
    sents: tuple[int, ...] = (0, 1),
    text: str | None = None,
    window_id: str | None = None,
    with_evidence: bool = False,
) -> WindowNLIObservation:
    text = text or f"{source} chunk {chunk} sentences {sents}."
    window_id = window_id or f"win-{source}-{chunk}-{'_'.join(map(str, sents))}"
    passage = RetrievedPassage(
        text=text,
        source_type="pdf",
        source_id=source,
        chunk_index=chunk,
        score=0.5,
        locator_type="evidence_window",
        locator={"window_id": window_id},
    )
    item = EvidenceItem.from_retrieved_passage(passage)
    result = NLIResult(
        evidence_id=item.evidence_id,
        scores=_DIST[kind],
        predicted_label=_LABEL[kind],
        model_id="m",
        model_revision="r",
    )
    return WindowNLIObservation(
        window_id=window_id,
        parent_evidence_id=f"parent-{source}-{chunk}",
        source_type="pdf",
        source_id=source,
        chunk_index=chunk,
        sentence_indices=sents,
        text=text,
        nli_result=result,
        evidence=item if with_evidence else None,
    )


def verdict(*observations: WindowNLIObservation, **kw):
    return aggregate_claim_verdict(CLAIM, list(observations), **kw)


# --- basic verdicts -------------------------------------------------------


def test_single_support_is_supported():
    out = verdict(obs("e"))
    assert out.verdict is Verdict.SUPPORTED
    assert out.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert out.independent_supporting_sources == 1
    assert not out.has_conflict


def test_single_contradiction_is_contradicted():
    out = verdict(obs("c"))
    assert out.verdict is Verdict.CONTRADICTED
    assert out.decisive_windows[0].label is NLILabel.CONTRADICTION


def test_neutral_only_is_insufficient():
    out = verdict(obs("n"), obs("n", chunk=1))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.NEUTRAL_ONLY


def test_no_evidence_is_insufficient_not_error():
    out = verdict()
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.NO_EVIDENCE
    assert out.stances == ()


def test_neutral_windows_do_not_veto_support():
    out = verdict(obs("e", sents=(0, 1)), obs("n", sents=(2, 3)))
    assert out.verdict is Verdict.SUPPORTED


# --- overlap / duplicates / independence ---------------------------------


def test_overlapping_windows_form_one_group_and_one_source():
    out = verdict(
        obs("e", sents=(0, 1)), obs("e", sents=(1, 2)), obs("e", sents=(2, 3))
    )
    assert len(out.overlap_groups) == 1
    assert out.overlap_groups[0].sentence_indices == (0, 1, 2, 3)
    assert out.independent_supporting_sources == 1


def test_disjoint_windows_make_separate_groups():
    out = verdict(obs("e", sents=(0, 1)), obs("n", sents=(3, 4)))
    assert len(out.overlap_groups) == 2


def test_exact_duplicate_windows_collapse_and_do_not_inflate():
    a = obs("e")
    out = verdict(a, a, obs("e", window_id="other-id"))  # same text, new id
    assert out.duplicates_collapsed == 2
    assert len(out.stances) == 1
    # Deterministic: lexicographically first window id is kept.
    assert out.stances[0].window_id == "other-id"
    assert out.stances[0].duplicate_window_ids == (a.window_id,)


def test_duplicate_support_cannot_satisfy_multi_source_requirement():
    policy = AggregationPolicy(min_supporting_sources=2)
    a = obs("e")
    out = verdict(a, a, obs("e", window_id="dup"), policy=policy)
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.INSUFFICIENT_SUPPORTING_SOURCES


def test_two_chunks_of_one_source_count_as_one_source():
    policy = AggregationPolicy(min_supporting_sources=2)
    out = verdict(obs("e", chunk=0), obs("e", chunk=1), policy=policy)
    assert out.independent_supporting_sources == 1
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_independent_sources_satisfy_multi_source_requirement():
    policy = AggregationPolicy(min_supporting_sources=2)
    out = verdict(obs("e", source="a"), obs("e", source="b"), policy=policy)
    assert out.independent_supporting_sources == 2
    assert out.verdict is Verdict.SUPPORTED


def test_same_window_id_with_different_content_is_rejected():
    with pytest.raises(AggregationInputError):
        verdict(obs("e", window_id="w"), obs("c", window_id="w"))


def test_identical_text_with_inconsistent_labels_is_rejected():
    with pytest.raises(AggregationInputError):
        verdict(
            obs("e", text="same", window_id="w1"),
            obs("c", text="same", window_id="w2"),
        )


# --- conflicts ------------------------------------------------------------


def test_conflict_within_same_overlap_group_is_preserved():
    out = verdict(obs("e", sents=(0, 1)), obs("c", sents=(1, 2)))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.has_conflict
    assert out.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP


def test_entailment_and_contradiction_in_different_windows_of_same_source():
    out = verdict(obs("e", chunk=0), obs("c", chunk=1))
    assert out.has_conflict
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert any(c.scope is ConflictScope.WITHIN_SOURCE for c in out.conflicts)
    assert {s.label for s in out.decisive_windows} == {
        NLILabel.ENTAILMENT,
        NLILabel.CONTRADICTION,
    }


def test_conflict_between_independent_sources():
    out = verdict(obs("e", source="a"), obs("c", source="b"))
    assert out.has_conflict
    assert any(c.scope is ConflictScope.CROSS_SOURCE for c in out.conflicts)
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE


def test_many_supports_cannot_erase_one_contradiction():
    supports = [obs("e", source=f"s{i}") for i in range(10)]
    out = verdict(*supports, obs("c", source="dissent"))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.has_conflict


def test_many_contradictions_cannot_erase_one_support():
    contras = [obs("c", source=f"s{i}") for i in range(10)]
    out = verdict(*contras, obs("e", source="dissent"))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE


# --- adversarial: unsafe SUPPORTED ---------------------------------------


def test_weak_contradiction_blocks_strong_support():
    out = verdict(obs("e", source="a"), obs("wc", source="b"))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.has_conflict


def test_weak_entailment_alone_is_not_supported():
    out = verdict(obs("we"))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.WEAK_ENTAILMENT_ONLY


def test_weak_contradiction_alone_is_not_contradicted():
    out = verdict(obs("wc"))
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.WEAK_CONTRADICTION_ONLY


def test_support_plus_neutral_noise_with_hidden_contradiction_chunk():
    out = verdict(
        obs("e", chunk=0, sents=(0, 1)),
        obs("n", chunk=0, sents=(2, 3)),
        obs("n", chunk=1, sents=(0, 1)),
        obs("c", chunk=2, sents=(4, 5)),
    )
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.has_conflict


def test_decisive_threshold_is_policy_not_hardcoded():
    out = verdict(obs("we"), policy=AggregationPolicy(min_decisive_probability=0.3))
    assert out.verdict is Verdict.SUPPORTED


# --- failures and malformed input ----------------------------------------


def test_provider_failure_raises_execution_error_with_cause():
    boom = RuntimeError("onnx failed")
    with pytest.raises(AggregationExecutionError) as info:
        verdict(obs("e"), provider_errors=[boom])
    assert info.value.__cause__ is boom


def test_provider_failure_is_never_a_verdict_even_without_observations():
    with pytest.raises(AggregationExecutionError):
        verdict(provider_errors=[RuntimeError("x")])


@pytest.mark.parametrize("claim", ["", "   ", None, 5])
def test_malformed_claim_rejected(claim):
    with pytest.raises(AggregationInputError):
        aggregate_claim_verdict(claim, [obs("e")])


def test_non_observation_rejected():
    with pytest.raises(AggregationInputError):
        aggregate_claim_verdict(CLAIM, [RuntimeError("provider failed")])


def test_string_observations_rejected():
    with pytest.raises(AggregationInputError):
        aggregate_claim_verdict(CLAIM, "abc")


@pytest.mark.parametrize(
    "field,value",
    [
        ("window_id", " "),
        ("source_id", ""),
        ("chunk_index", True),
        ("chunk_index", -1),
        ("sentence_indices", ()),
        ("sentence_indices", (2, 1)),
        ("sentence_indices", (True,)),
        ("text", "  "),
    ],
)
def test_malformed_observation_fields_rejected(field, value):
    import dataclasses

    bad = dataclasses.replace(obs("e"), **{field: value})
    with pytest.raises(AggregationInputError):
        verdict(bad)


def test_model_construct_bypass_is_detected():
    good = obs("e")
    forged = NLIResult.model_construct(
        evidence_id=good.nli_result.evidence_id,
        scores=_DIST["c"],
        predicted_label=NLILabel.ENTAILMENT,  # inconsistent with scores
        model_id="m",
        model_revision="r",
    )
    import dataclasses

    with pytest.raises(AggregationInputError):
        verdict(dataclasses.replace(good, nli_result=forged))


def test_invalid_policy_rejected():
    with pytest.raises(AggregationInputError):
        AggregationPolicy(min_decisive_probability=float("nan"))
    with pytest.raises(AggregationInputError):
        AggregationPolicy(min_supporting_sources=0)
    with pytest.raises(AggregationInputError):
        AggregationPolicy(min_supporting_sources=True)


# --- determinism / provenance / contract integration ---------------------


def test_result_is_independent_of_input_order():
    items = [
        obs("e", chunk=0),
        obs("n", chunk=1),
        obs("c", chunk=2, source="b"),
        obs("e", chunk=0, sents=(1, 2)),
    ]
    baseline = verdict(*items)
    rng = random.Random(7)
    for _ in range(10):
        shuffled = items[:]
        rng.shuffle(shuffled)
        assert verdict(*shuffled) == baseline
    assert verdict(*items) == baseline


def test_provenance_is_preserved():
    o = obs("e", source="doc-z", chunk=4, sents=(2, 3))
    out = verdict(o)
    s = out.stances[0]
    assert (s.source_id, s.chunk_index, s.sentence_indices) == ("doc-z", 4, (2, 3))
    assert s.window_id == o.window_id
    assert s.parent_evidence_id == o.parent_evidence_id
    assert s.nli_evidence_id == o.nli_result.evidence_id
    assert (s.model_id, s.model_revision) == ("m", "r")
    assert out.sources[0].entailment_windows == (o.window_id,)


def test_maps_to_frozen_claim_verification_result():
    items = [obs("e", with_evidence=True), obs("n", chunk=1, with_evidence=True)]
    out = verdict(*items)
    result = to_claim_verification_result(out, items)
    assert isinstance(result, ClaimVerificationResult)
    assert result.verdict is Verdict.SUPPORTED
    assert len(result.evidence) == 2 and len(result.nli_results) == 2
    assert result.has_conflicting_evidence is False


def test_conflict_survives_mapping_even_with_insufficient_verdict():
    items = [obs("e", with_evidence=True), obs("c", chunk=1, with_evidence=True)]
    result = to_claim_verification_result(verdict(*items), items)
    assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert result.has_conflicting_evidence is True


def test_mapping_requires_evidence_items():
    items = [obs("e")]
    with pytest.raises(AggregationInputError):
        to_claim_verification_result(verdict(*items), items)


def test_mapping_empty_outcome_is_valid():
    result = to_claim_verification_result(verdict(), [])
    assert result.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert result.evidence == ()


# --- min_conflict_probability & disagreement preservation ----------------


def _custom_obs(
    label: NLILabel,
    scores: NLIScores,
    *,
    source: str = "doc-a",
    chunk: int = 0,
    sents: tuple[int, ...] = (0, 1),
    window_id: str | None = None,
) -> WindowNLIObservation:
    window_id = window_id or f"win-{source}-{chunk}-{'_'.join(map(str, sents))}-{label.value}"
    text = f"{source} chunk {chunk} sentences {sents} ({label.value})."
    passage = RetrievedPassage(
        text=text,
        source_type="pdf",
        source_id=source,
        chunk_index=chunk,
        score=0.5,
        locator_type="evidence_window",
        locator={"window_id": window_id},
    )
    item = EvidenceItem.from_retrieved_passage(passage)
    result = NLIResult(
        evidence_id=item.evidence_id,
        scores=scores,
        predicted_label=label,
        model_id="m",
        model_revision="r",
    )
    return WindowNLIObservation(
        window_id=window_id,
        parent_evidence_id=f"parent-{source}-{chunk}",
        source_type="pdf",
        source_id=source,
        chunk_index=chunk,
        sentence_indices=sents,
        text=text,
        nli_result=result,
        evidence=item,
    )


def test_strong_entailment_with_subthreshold_contradiction_remains_supported():
    policy = experimental_m16_aggregation_policy()
    strong_e = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05),
        source="doc-a",
    )
    weak_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.20, contradiction=0.45, neutral=0.35),
        source="doc-b",
    )
    out = verdict(strong_e, weak_c, policy=policy)
    assert out.verdict is Verdict.SUPPORTED
    assert out.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert out.has_conflict is False
    assert out.has_disagreement is True
    assert len(out.conflicts) == 1
    assert out.conflicts[0].scope is ConflictScope.CROSS_SOURCE
    assert [s.window_id for s in out.decisive_windows] == [strong_e.window_id]


def test_strong_contradiction_with_subthreshold_entailment_remains_contradicted():
    policy = experimental_m16_aggregation_policy()
    strong_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.05, contradiction=0.88, neutral=0.07),
        source="doc-a",
    )
    weak_e = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.45, contradiction=0.20, neutral=0.35),
        source="doc-b",
    )
    out = verdict(strong_c, weak_e, policy=policy)
    assert out.verdict is Verdict.CONTRADICTED
    assert out.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE
    assert out.has_conflict is False
    assert out.has_disagreement is True
    assert len(out.conflicts) == 1
    assert [s.window_id for s in out.decisive_windows] == [strong_c.window_id]


def test_decisive_opposing_signals_produce_conflicting_evidence():
    policy = experimental_m16_aggregation_policy()
    strong_e = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05),
        source="doc-a",
    )
    strong_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.05, contradiction=0.85, neutral=0.10),
        source="doc-b",
    )
    out = verdict(strong_e, strong_c, policy=policy)
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out.has_conflict is True
    assert out.has_disagreement is True

    # Even if min_conflict_probability is higher than decisive thresholds,
    # decisive opposing signals must still conflict.
    high_conflict_policy = AggregationPolicy(
        min_entailment_probability=0.80,
        min_contradiction_probability=0.75,
        min_conflict_probability=0.95,
    )
    out_high = verdict(strong_e, strong_c, policy=high_conflict_policy)
    assert out_high.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out_high.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out_high.has_conflict is True


def test_no_conflict_threshold_preserves_legacy_blocking_behavior():
    legacy_policy = AggregationPolicy(min_conflict_probability=None)
    out = verdict(obs("e", source="a"), obs("wc", source="b"), policy=legacy_policy)
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out.has_conflict is True
    assert out.has_disagreement is True


def test_overlap_group_with_subthreshold_and_blocking_opposing_signals():
    policy = experimental_m16_aggregation_policy()
    strong_e = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.90, contradiction=0.05, neutral=0.05),
        source="doc-a",
        chunk=0,
        sents=(0, 1),
    )
    weak_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.20, contradiction=0.45, neutral=0.35),
        source="doc-a",
        chunk=0,
        sents=(1, 2),
    )
    out_weak = verdict(strong_e, weak_c, policy=policy)
    assert len(out_weak.overlap_groups) == 1
    assert out_weak.verdict is Verdict.SUPPORTED
    assert out_weak.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert out_weak.has_conflict is False
    assert out_weak.has_disagreement is True
    assert out_weak.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP

    nondecisive_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.10, contradiction=0.65, neutral=0.25),
        source="doc-a",
        chunk=0,
        sents=(1, 2),
    )
    out_nondecisive = verdict(strong_e, nondecisive_c, policy=policy)
    assert len(out_nondecisive.overlap_groups) == 1
    assert out_nondecisive.verdict is Verdict.SUPPORTED
    assert out_nondecisive.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert out_nondecisive.has_conflict is False
    assert out_nondecisive.has_disagreement is True
    assert out_nondecisive.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP
    assert [s.window_id for s in out_nondecisive.decisive_windows] == [strong_e.window_id]

    decisive_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.05, contradiction=0.80, neutral=0.15),
        source="doc-a",
        chunk=0,
        sents=(1, 2),
    )
    out_blocking = verdict(strong_e, decisive_c, policy=policy)
    assert len(out_blocking.overlap_groups) == 1
    assert out_blocking.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out_blocking.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out_blocking.has_conflict is True
    assert out_blocking.has_disagreement is True
    assert out_blocking.conflicts[0].scope is ConflictScope.WITHIN_OVERLAP_GROUP


def test_northstar_regression_decisive_entailment_beats_nondecisive_contradictions():
    policy = experimental_m16_aggregation_policy()
    e1 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.8948, contradiction=0.0526, neutral=0.0526),
        source="northstar",
        chunk=4,
        sents=(2, 3),
        window_id="w-e1",
    )
    e2 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.8401, contradiction=0.0799, neutral=0.0800),
        source="northstar",
        chunk=5,
        sents=(0, 1),
        window_id="w-e2",
    )
    c1 = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.0500, contradiction=0.6222, neutral=0.3278),
        source="northstar",
        chunk=8,
        sents=(0, 1),
        window_id="w-c1",
    )
    c2 = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.0400, contradiction=0.7147, neutral=0.2453),
        source="northstar",
        chunk=8,
        sents=(1, 2),
        window_id="w-c2",
    )
    out = verdict(e1, e2, c1, c2, policy=policy)
    assert out.verdict is Verdict.SUPPORTED
    assert out.reason_code is ReasonCode.SUPPORTED_BY_ENTAILMENT
    assert out.has_conflict is False
    assert out.has_disagreement is True
    assert len(out.stances) == 4
    assert {s.window_id for s in out.decisive_windows} == {"w-e1", "w-e2"}
    assert out.conflicts
    assert set(out.conflicts[0].contradiction_windows) == {"w-c1", "w-c2"}


def test_decisive_contradiction_beats_nondecisive_entailments():
    policy = experimental_m16_aggregation_policy()
    c1 = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.04, contradiction=0.88, neutral=0.08),
        source="doc-a",
        chunk=0,
        sents=(0, 1),
        window_id="w-c1",
    )
    e1 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.65, contradiction=0.10, neutral=0.25),
        source="doc-b",
        chunk=0,
        sents=(0, 1),
        window_id="w-e1",
    )
    e2 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.74, contradiction=0.10, neutral=0.16),
        source="doc-b",
        chunk=1,
        sents=(0, 1),
        window_id="w-e2",
    )
    out = verdict(c1, e1, e2, policy=policy)
    assert out.verdict is Verdict.CONTRADICTED
    assert out.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE
    assert out.has_conflict is False
    assert out.has_disagreement is True
    assert len(out.stances) == 3
    assert [s.window_id for s in out.decisive_windows] == ["w-c1"]


def test_multiple_weak_opposing_signals_without_decisive_side():
    policy = experimental_m16_aggregation_policy()
    # Both sides >= min_conflict_probability (0.60) but neither decisive -> blocking conflict.
    e1 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.66, contradiction=0.14, neutral=0.20),
        source="doc-a",
        window_id="w-e1",
    )
    c1 = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.12, contradiction=0.64, neutral=0.24),
        source="doc-b",
        window_id="w-c1",
    )
    out_above = verdict(e1, c1, policy=policy)
    assert out_above.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out_above.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out_above.has_conflict is True
    assert out_above.has_disagreement is True

    # Both sides below min_conflict_probability (0.60) -> non-blocking disagreement.
    e2 = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.55, contradiction=0.20, neutral=0.25),
        source="doc-a",
        window_id="w-e2",
    )
    c2 = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.20, contradiction=0.55, neutral=0.25),
        source="doc-b",
        window_id="w-c2",
    )
    out_below = verdict(e2, c2, policy=policy)
    assert out_below.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out_below.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out_below.has_conflict is False
    assert out_below.has_disagreement is True


def test_unset_policy_thresholds_preserve_legacy_conflict_behavior():
    policy = AggregationPolicy(
        min_entailment_probability=None,
        min_contradiction_probability=None,
        min_conflict_probability=None,
    )
    strong_e = _custom_obs(
        NLILabel.ENTAILMENT,
        NLIScores(entailment=0.89, contradiction=0.05, neutral=0.06),
        source="doc-a",
    )
    weak_c = _custom_obs(
        NLILabel.CONTRADICTION,
        NLIScores(entailment=0.10, contradiction=0.62, neutral=0.28),
        source="doc-b",
    )
    out = verdict(strong_e, weak_c, policy=policy)
    assert out.verdict is Verdict.INSUFFICIENT_EVIDENCE
    assert out.reason_code is ReasonCode.CONFLICTING_EVIDENCE
    assert out.has_conflict is True
    assert out.has_disagreement is True
