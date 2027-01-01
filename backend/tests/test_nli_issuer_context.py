"""Focused unit and boundary tests for E1-A benchmark-gated NLI issuer context."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import importlib.util
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from app.schemas.verification import EvidenceItem, NLILabel, Verdict
from app.services.claim_reasoning import entailment_guard, evaluate_arithmetic_claim
from app.services.claim_relevance import assess_windows
from app.services.evidence_windowing import build_window_2_windows
from app.services.nli_provider import (
    CrossEncoderNLIProvider,
    NLIInferenceError,
    NLIInputError,
    SourceIssuerMetadata,
    build_source_issuer_map,
    format_nli_premise_with_issuer,
)
from app.services.vector_store import RetrievedPassage
from app.services.verification_pipeline import (
    VerificationPipelineService,
    resolve_policy_profile,
)
from tests.test_nli_provider import (
    FAKE_ONNX_SHA256,
    FakeSession,
    FakeTokenizer,
    TEST_MODEL_ID,
    TEST_REVISION,
    _snapshot_file_hashes,
    _write_snapshot,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "datasets"
    / "vm_p1_relevance_real_v1"
    / "manifests"
    / "dataset_manifest.json"
)
EXPERIMENT_CONFIG_PATH = REPO_ROOT / "benchmarks" / "config" / "e1a_issuer_context_v1.json"
EVAL_HARNESS_PATH = REPO_ROOT / "benchmarks" / "scripts" / "run_vm_p1_relevance_real_eval.py"


def _make_evidence(
    text: str,
    *,
    source_type: str = "pdf",
    source_id: str = "doc-ftnt",
    chunk_index: int = 0,
    page_number: int = 1,
) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type=source_type,
            source_id=source_id,
            chunk_index=chunk_index,
            score=0.9,
            locator_type="page" if source_type == "pdf" else "url",
            locator={"page_number": page_number} if source_type == "pdf" else {"url": "https://example.com"},
        )
    )


def _build_provider(
    tmp_path: Path,
    *,
    max_length: int = 512,
    enable_issuer_context: bool = False,
    source_context_map: Any = None,
) -> tuple[CrossEncoderNLIProvider, FakeTokenizer, FakeSession]:
    snap = _write_snapshot(tmp_path)
    tok = FakeTokenizer()
    sess = FakeSession()
    provider = CrossEncoderNLIProvider(
        model_id=TEST_MODEL_ID,
        model_revision=TEST_REVISION,
        onnx_filename="onnx/model.onnx",
        expected_sha256=FAKE_ONNX_SHA256,
        expected_file_sha256=_snapshot_file_hashes(snap),
        expected_labels={0: "contradiction", 1: "entailment", 2: "neutral"},
        max_length=max_length,
        snapshot_resolver=lambda: snap,
        tokenizer_loader=lambda _p: tok,
        session_factory=lambda _p, _t: sess,
        enable_issuer_context=enable_issuer_context,
        source_context_map=source_context_map,
    )
    return provider, tok, sess


def _load_eval_harness_module() -> Any:
    spec = importlib.util.spec_from_file_location("vm_p1_eval_harness", EVAL_HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StubRetrievalService:
    def __init__(self, passages: list[RetrievedPassage]) -> None:
        self._passages = list(passages)

    def retrieve(
        self,
        *,
        query: str,
        top_k: int | None = None,
        source_type: str | None = None,
        source_id: str | None = None,
        document_id: str | None = None,
    ) -> list[RetrievedPassage]:
        return list(self._passages)


def test_disabled_mode_produces_exact_baseline_tokenizer_inputs(tmp_path: Path) -> None:
    raw_text = "Total revenue was $6.8 billion."
    ev = _make_evidence(raw_text, source_id="doc-ftnt")
    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata(source_type="pdf", source_id="doc-ftnt", issuer="Fortinet, Inc.")]
    )

    provider_default, tok_default, _ = _build_provider(tmp_path / "default")
    provider_disabled_with_map, tok_disabled, _ = _build_provider(
        tmp_path / "disabled_with_map",
        enable_issuer_context=False,
        source_context_map=ctx_map,
    )

    assert provider_default.enable_issuer_context is False
    assert provider_disabled_with_map.enable_issuer_context is False

    claim = "Fortinet reported revenue of $6.8 billion."
    res_default = provider_default.evaluate(claim, [ev])
    res_disabled = provider_disabled_with_map.evaluate(claim, [ev])

    assert tok_default.calls == [(raw_text, claim)]
    assert tok_disabled.calls == [(raw_text, claim)]
    assert tok_disabled.calls == tok_default.calls
    assert provider_default.issuer_context_events == ()
    assert provider_disabled_with_map.issuer_context_events == ()
    assert res_default == res_disabled


def test_missing_metadata_falls_back_to_exact_raw_evidence(tmp_path: Path) -> None:
    raw_text = "Operating income reached $2.1 billion."
    ev_missing = _make_evidence(raw_text, source_id="doc-unknown")
    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata(source_type="pdf", source_id="doc-ftnt", issuer="Fortinet, Inc.")]
    )
    provider, tok, _ = _build_provider(
        tmp_path,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )

    claim = "Operating income reached $2.1 billion."
    results = provider.evaluate(claim, [ev_missing])

    assert tok.calls == [(raw_text, claim)]
    assert results[0].evidence_id == ev_missing.evidence_id
    events = provider.issuer_context_events
    assert len(events) == 1
    assert events[0].status == "missing"
    assert events[0].evidence_id == ev_missing.evidence_id
    assert events[0].issuer is None


def test_per_source_isolation_in_mixed_document_batch(tmp_path: Path) -> None:
    ev_ftnt = _make_evidence("Revenue was $6.8 billion.", source_type="pdf", source_id="doc-1", chunk_index=0)
    ev_ddog = _make_evidence("Revenue was $3.4 billion.", source_type="pdf", source_id="doc-2", chunk_index=0)
    ev_web_same_id = _make_evidence(
        "Revenue was $3.4 billion.", source_type="web", source_id="doc-1", chunk_index=0
    )
    ev_unmapped = _make_evidence("Revenue was $10 billion.", source_type="pdf", source_id="doc-3", chunk_index=0)

    ctx_map = build_source_issuer_map(
        [
            SourceIssuerMetadata(source_type="pdf", source_id="doc-1", issuer="Fortinet, Inc."),
            SourceIssuerMetadata(source_type="pdf", source_id="doc-2", issuer="Datadog, Inc."),
        ]
    )
    provider, tok, _ = _build_provider(
        tmp_path,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )

    claim = "Annual revenue increased year over year."
    results = provider.evaluate(claim, [ev_ftnt, ev_ddog, ev_web_same_id, ev_unmapped])

    assert tok.calls == [
        ("Document issuer: Fortinet, Inc.\nEvidence: Revenue was $6.8 billion.", claim),
        ("Document issuer: Datadog, Inc.\nEvidence: Revenue was $3.4 billion.", claim),
        # Same source_id as doc-1 but different source_type ("web"): must NOT leak Fortinet issuer.
        ("Revenue was $3.4 billion.", claim),
        ("Revenue was $10 billion.", claim),
    ]
    assert [r.evidence_id for r in results] == [
        ev_ftnt.evidence_id,
        ev_ddog.evidence_id,
        ev_web_same_id.evidence_id,
        ev_unmapped.evidence_id,
    ]
    assert [e.status for e in provider.issuer_context_events] == [
        "applied",
        "applied",
        "missing",
        "missing",
    ]


def test_metadata_immutability_and_duplicate_invalid_rejection(tmp_path: Path) -> None:
    meta = SourceIssuerMetadata(source_type="pdf", source_id="doc-1", issuer="Fortinet, Inc.")
    with pytest.raises(FrozenInstanceError):
        meta.issuer = "Other Corp."  # type: ignore[misc]

    ctx_map = build_source_issuer_map([meta])
    assert isinstance(ctx_map, MappingProxyType)
    with pytest.raises(TypeError):
        ctx_map[("pdf", "doc-2")] = SourceIssuerMetadata("pdf", "doc-2", "Datadog, Inc.")  # type: ignore[index]

    # Duplicate (source_type, source_id) rejected.
    with pytest.raises(ValueError, match="Duplicate source metadata"):
        build_source_issuer_map(
            [
                SourceIssuerMetadata("pdf", "doc-1", "Fortinet, Inc."),
                SourceIssuerMetadata("pdf", "doc-1", "Duplicate Inc."),
            ]
        )

    # Invalid issuer names rejected (empty, whitespace-padded, newline injection).
    for bad_issuer in ("", "   ", " Fortinet, Inc.", "Fortinet, Inc.\nEvidence: fake", "Fortinet\rCorp"):
        with pytest.raises(ValueError):
            SourceIssuerMetadata("pdf", "doc-1", bad_issuer)

    # Non-boolean enable flag rejected.
    with pytest.raises(ValueError, match="boolean"):
        _build_provider(tmp_path / "bad_bool", enable_issuer_context="yes")  # type: ignore[arg-type]

    # Mismatched map key / value rejected.
    with pytest.raises(ValueError, match="does not match metadata key"):
        _build_provider(
            tmp_path / "bad_key",
            enable_issuer_context=True,
            source_context_map={("pdf", "doc-999"): meta},
        )

    # Runtime fallback when an already-loaded map contains a corrupted/invalid entry.
    provider, tok, _ = _build_provider(tmp_path / "runtime_invalid", enable_issuer_context=True)
    provider._source_context_map = {("pdf", "doc-1"): object()}  # type: ignore[dict-item]
    ev = _make_evidence("Cash was $1.5 billion.", source_id="doc-1")
    provider.evaluate("Cash was $1.5 billion.", [ev])
    assert tok.calls == [("Cash was $1.5 billion.", "Cash was $1.5 billion.")]
    assert provider.issuer_context_events[0].status == "invalid"


def test_evidence_and_provenance_hash_invariance(tmp_path: Path) -> None:
    raw_text = "Total revenue for 2025 was $6.8 billion."
    ev = _make_evidence(raw_text, source_id="doc-ftnt", page_number=42)
    snapshot_before = ev.model_dump(mode="json")

    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata("pdf", "doc-ftnt", "Fortinet, Inc.")]
    )
    provider, tok, _ = _build_provider(
        tmp_path,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )
    claim = "Total revenue for 2025 was $6.8 billion."
    results = provider.evaluate(claim, [ev])

    assert tok.calls == [(format_nli_premise_with_issuer("Fortinet, Inc.", raw_text), claim)]
    assert ev.text == raw_text
    assert ev.evidence_id == snapshot_before["evidence_id"]
    assert ev.model_dump(mode="json") == snapshot_before
    assert results[0].evidence_id == snapshot_before["evidence_id"]


def test_deterministic_guards_arithmetic_and_relevance_unaffected(tmp_path: Path) -> None:
    doc_id = "d827b4a6-5657-5f77-b8b1-5295218ca8aa"
    passage = RetrievedPassage(
        text="Total revenue was $500 million and net income was $100 million.",
        source_type="pdf",
        source_id=doc_id,
        chunk_index=0,
        score=0.95,
        locator_type="page",
        locator={"page_number": 10},
    )
    claim = "Fortinet reported total revenue of $500 million and net income of $100 million."

    parent_ev = EvidenceItem.from_retrieved_passage(passage)
    windows = build_window_2_windows(parent_ev)
    rel_before = assess_windows(claim, windows)
    guard_before = entailment_guard(claim, windows[0].text)
    arith_before = evaluate_arithmetic_claim(claim, [(w.window_id, w.text) for w in windows])

    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata("pdf", doc_id, "Fortinet, Inc.")]
    )
    provider_off, tok_off, _ = _build_provider(tmp_path / "off", enable_issuer_context=False)
    provider_on, tok_on, _ = _build_provider(
        tmp_path / "on",
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )
    policy = resolve_policy_profile("experimental_m1_6")

    pipe_off = VerificationPipelineService(
        retrieval_service=_StubRetrievalService([passage]),
        nli_provider=provider_off,
    )
    pipe_on = VerificationPipelineService(
        retrieval_service=_StubRetrievalService([passage]),
        nli_provider=provider_on,
    )

    resp_off = pipe_off.verify_text(claim, document_id=doc_id, policy=policy)
    resp_on = pipe_on.verify_text(claim, document_id=doc_id, policy=policy)

    # NLI received issuer context only when enabled.
    assert tok_off.calls[0][0] == passage.text
    assert tok_on.calls[0][0] == f"Document issuer: Fortinet, Inc.\nEvidence: {passage.text}"

    # Provenance, window text, evidence IDs, relevance, guards, and verdicts are completely unchanged.
    ac_off = resp_off.claims[0].atomic_claims[0]
    ac_on = resp_on.claims[0].atomic_claims[0]
    assert ac_on.verdict == ac_off.verdict == Verdict.SUPPORTED
    assert ac_on.evidence_items == ac_off.evidence_items
    assert ac_on.rejected_evidence == ac_off.rejected_evidence
    assert ac_on.evidence_items[0].text == passage.text
    assert ac_on.evidence_items[0].evidence_id == ac_off.evidence_items[0].evidence_id
    assert ac_on.evidence_items[0].parent_evidence_id == parent_ev.evidence_id
    assert ac_on.evidence_items[0].nli_label is NLILabel.ENTAILMENT

    # Direct guards/relevance outputs remain identical.
    assert assess_windows(claim, windows) == rel_before
    assert entailment_guard(claim, windows[0].text) == guard_before
    assert evaluate_arithmetic_claim(claim, [(w.window_id, w.text) for w in windows]) == arith_before


def test_context_induced_token_overflow_falls_back_to_raw_evidence(tmp_path: Path) -> None:
    # FakeTokenizer counts whitespace tokens + 4 special tokens.
    # raw premise (10 tokens) + claim (2 tokens) + 4 specials = 16 tokens (fits in max_length=16).
    # issuer header adds 5 whitespace tokens ("Document issuer: Fortinet, Inc.\nEvidence:") -> 21 tokens (overflow!).
    raw_text = "one two three four five six seven eight nine ten"
    claim = "alpha beta"
    ev = _make_evidence(raw_text, source_id="doc-ftnt")
    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata("pdf", "doc-ftnt", "Fortinet, Inc.")]
    )

    provider, tok, _ = _build_provider(
        tmp_path / "fallback",
        max_length=16,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )
    results = provider.evaluate(claim, [ev])

    assert len(tok.calls) == 2
    assert tok.calls[0] == (f"Document issuer: Fortinet, Inc.\nEvidence: {raw_text}", claim)
    assert tok.calls[1] == (raw_text, claim)
    assert results[0].evidence_id == ev.evidence_id
    events = provider.issuer_context_events
    assert len(events) == 1
    assert events[0].status == "overflow_fallback"
    assert events[0].issuer == "Fortinet, Inc."
    assert events[0].contextual_token_count == 21
    assert events[0].raw_token_count == 16
    assert events[0].effective_max_length == 16

    # Raw evidence itself exceeding max_length must still raise NLIInputError (no silent truncation)
    # and must NOT record or log a successful overflow_fallback event.
    provider_strict, _, _ = _build_provider(
        tmp_path / "raw_overflow",
        max_length=12,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )
    with pytest.raises(NLIInputError, match="Truncation is not permitted"):
        provider_strict.evaluate(claim, [ev])
    assert provider_strict.issuer_context_events == ()


def test_dual_overflow_raises_without_fallback_diagnostic_or_log(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_text = "one two three four five six seven eight nine ten"
    claim = "alpha beta"
    ev = _make_evidence(raw_text, source_id="doc-ftnt")
    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata("pdf", "doc-ftnt", "Fortinet, Inc.")]
    )

    provider, tok, _ = _build_provider(
        tmp_path / "dual_overflow",
        max_length=12,
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )
    with caplog.at_level("WARNING", logger="app.services.nli_provider"):
        with pytest.raises(NLIInputError, match="Truncation is not permitted"):
            provider.evaluate(claim, [ev])

    assert len(tok.calls) == 2
    assert provider.issuer_context_events == ()
    assert not any("overflow" in rec.getMessage().lower() for rec in caplog.records)


def test_failed_inference_records_no_stale_events_and_next_success_records_only_own(
    tmp_path: Path,
) -> None:
    ev_fail = _make_evidence("Revenue was $1.0 billion.", source_id="doc-ftnt", chunk_index=0)
    ev_ok = _make_evidence("Revenue was $2.0 billion.", source_id="doc-ftnt", chunk_index=1)
    ctx_map = build_source_issuer_map(
        [SourceIssuerMetadata("pdf", "doc-ftnt", "Fortinet, Inc.")]
    )

    provider, _, sess = _build_provider(
        tmp_path / "lifecycle",
        enable_issuer_context=True,
        source_context_map=ctx_map,
    )

    original_run = sess.run

    def _fail_run(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated onnx failure")

    sess.run = _fail_run  # type: ignore[method-assign]
    with pytest.raises(NLIInferenceError, match="simulated onnx failure"):
        provider.evaluate("Revenue was $1.0 billion.", [ev_fail])

    assert provider.issuer_context_events == ()

    sess.run = original_run  # type: ignore[method-assign]
    results = provider.evaluate("Revenue was $2.0 billion.", [ev_ok])
    assert len(results) == 1
    events = provider.issuer_context_events
    assert len(events) == 1
    assert events[0].evidence_id == ev_ok.evidence_id
    assert events[0].status == "applied"
    assert events[0].issuer == "Fortinet, Inc."


def test_protected_run_labels_refuse_overwrite_and_e1a_remains_usable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_eval_harness_module()
    expected_protected = {
        "table_windows_v1",
        "baseline",
        "c1_zero_df_entity_clamp_v1",
        "retrieval_fullpool_v1",
    }
    assert expected_protected.issubset(harness.PROTECTED_RUN_LABELS)

    for label in sorted(expected_protected):
        with pytest.raises(SystemExit, match=f"Refusing to overwrite protected.*{label}"):
            harness.run_evaluation(label, "deberta_fp32", overwrite=True)

    exp_cfg = json.loads(EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8"))
    e1a_label = exp_cfg["run_label"]
    assert e1a_label == "e1a_issuer_context_v1"
    assert e1a_label not in harness.PROTECTED_RUN_LABELS

    # Verify E1-A output directory passes the overwrite/protection guard when redirected to a temp dir.
    fake_results_root = tmp_path / "results"
    monkeypatch.setattr(harness, "RESULTS_ROOT", fake_results_root)
    sentinel_error = RuntimeError("reached_post_guard")
    monkeypatch.setattr(harness, "ensure_indexed", lambda *_a, **_kw: (_ for _ in ()).throw(sentinel_error))

    with pytest.raises(RuntimeError, match="reached_post_guard"):
        harness.run_evaluation(
            e1a_label,
            "deberta_fp32",
            overwrite=False,
            enable_issuer_context=True,
            experiment_config_path=str(EXPERIMENT_CONFIG_PATH),
        )
    assert (fake_results_root / e1a_label).is_dir()


def test_manifest_mapping_builder_and_separate_experiment_config() -> None:
    harness = _load_eval_harness_module()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ctx_map = harness.build_issuer_context_map_from_manifest(manifest)

    assert isinstance(ctx_map, MappingProxyType)
    assert len(ctx_map) == 4
    expected_issuers = {
        ("pdf", "d827b4a6-5657-5f77-b8b1-5295218ca8aa"): "Fortinet, Inc.",
        ("pdf", "47c8600d-2be8-5db3-84db-6fde56249a35"): "Datadog, Inc.",
        ("pdf", "c727eb91-525e-5894-857c-81a4671eb089"): "Texas Instruments Incorporated",
        ("pdf", "7566fa55-03ed-5133-b015-7e854a2efc1b"): "Cisco Systems, Inc.",
    }
    for key, issuer in expected_issuers.items():
        assert ctx_map[key].issuer == issuer
        assert not ctx_map[key].issuer.lower().endswith(".pdf")

    # Duplicate document_id rejected.
    dup_manifest = {"documents": [manifest["documents"][0], manifest["documents"][0]]}
    with pytest.raises(ValueError, match="Duplicate source metadata"):
        harness.build_issuer_context_map_from_manifest(dup_manifest)

    # Missing publisher rejected (never falls back to filename).
    bad_doc = dict(manifest["documents"][0])
    bad_doc["publisher"] = ""
    with pytest.raises(ValueError, match="publisher"):
        harness.build_issuer_context_map_from_manifest({"documents": [bad_doc]})

    # Separate experiment config preserves table_windows_v1.
    exp_cfg = json.loads(EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert exp_cfg["run_label"] != "table_windows_v1"
    assert exp_cfg["enable_issuer_context"] is True
    assert "table_windows_v1" in exp_cfg["preserve_existing_runs"]
