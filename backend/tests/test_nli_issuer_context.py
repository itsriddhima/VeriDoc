"""Focused unit and boundary tests for E1-A benchmark-gated NLI issuer context."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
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


def _synthetic_four_source_manifest() -> dict[str, Any]:
    """Build an inline synthetic four-document manifest with zero private dataset dependency."""
    return {
        "dataset_id": "synthetic_issuer_context_fixture_v1",
        "version": "1.0.0",
        "documents": [
            {
                "doc_key": "DOC-ALPHA-2025",
                "document_id": "11111111-1111-5111-8111-111111111111",
                "filename": "alpha_fy2025_form_10k.pdf",
                "relative_path": "source_documents/alpha_fy2025_form_10k.pdf",
                "publisher": (
                    "Northwind Analytics, Inc. "
                    "(filed with the U.S. Securities and Exchange Commission via EDGAR)"
                ),
                "page_count": 10,
                "sha256": "a" * 64,
            },
            {
                "doc_key": "DOC-BETA-2025",
                "document_id": "22222222-2222-5222-8222-222222222222",
                "filename": "beta_fy2025_annual_report.pdf",
                "relative_path": "source_documents/beta_fy2025_annual_report.pdf",
                "publisher": (
                    "Contoso Cloud Corp. "
                    "(filed with the U.S. Securities and Exchange Commission via EDGAR)"
                ),
                "page_count": 12,
                "sha256": "b" * 64,
            },
            {
                "doc_key": "DOC-GAMMA-2025",
                "document_id": "33333333-3333-5333-8333-333333333333",
                "filename": "gamma_2025_ars.pdf",
                "relative_path": "source_documents/gamma_2025_ars.pdf",
                "publisher": (
                    "Fabrikam Semiconductors Incorporated "
                    "(filed with the U.S. Securities and Exchange Commission via EDGAR)"
                ),
                "page_count": 14,
                "sha256": "c" * 64,
            },
            {
                "doc_key": "DOC-DELTA-2026",
                "document_id": "44444444-4444-5444-8444-444444444444",
                "filename": "delta_fy2026_ars.pdf",
                "relative_path": "source_documents/delta_fy2026_ars.pdf",
                "publisher": (
                    "Litware Networks, Inc. "
                    "(filed with the U.S. Securities and Exchange Commission via EDGAR)"
                ),
                "page_count": 8,
                "sha256": "d" * 64,
            },
        ],
    }


def _write_synthetic_dataset_fixture(dataset_dir: Path) -> dict[str, Any]:
    """Create a minimal temporary dataset fixture with valid SHA-256 manifest hashes."""
    claims_dir = dataset_dir / "claims"
    ann_dir = dataset_dir / "annotations"
    ev_dir = dataset_dir / "evidence"
    manifests_dir = dataset_dir / "manifests"
    for sub in (claims_dir, ann_dir, ev_dir, manifests_dir):
        sub.mkdir(parents=True, exist_ok=True)

    doc_id = "11111111-1111-5111-8111-111111111111"
    claims_bytes = (
        json.dumps(
            {
                "claim_id": "SYN-001",
                "doc_key": "DOC-ALPHA-2025",
                "document_id": doc_id,
                "claim_text": "Northwind Analytics reported revenue of $120 million in FY2025.",
            }
        )
        + "\n"
    ).encode("utf-8")
    ann_bytes = (
        json.dumps(
            {
                "claim_id": "SYN-001",
                "doc_key": "DOC-ALPHA-2025",
                "document_id": doc_id,
                "claim_types": ["direct_factual", "numeric"],
                "claim_text": "Northwind Analytics reported revenue of $120 million in FY2025.",
                "ground_truth_label": "SUPPORTED",
                "gold_pages": [3],
                "also_valid_pages": [],
            }
        )
        + "\n"
    ).encode("utf-8")
    ev_bytes = (
        json.dumps(
            {
                "claim_id": "SYN-001",
                "ground_truth_label": "SUPPORTED",
                "gold_pages": [3],
                "also_valid_pages": [],
                "distinctive_match_substrings": ["revenue", "$120 million"],
                "require_all_substrings_in_single_passage": True,
            }
        )
        + "\n"
    ).encode("utf-8")

    claims_path = claims_dir / "claims_v1.jsonl"
    ann_path = ann_dir / "annotations_v1.jsonl"
    ev_path = ev_dir / "gold_evidence_passages_v1.jsonl"
    claims_path.write_bytes(claims_bytes)
    ann_path.write_bytes(ann_bytes)
    ev_path.write_bytes(ev_bytes)

    claims_sha = hashlib.sha256(claims_bytes).hexdigest()
    ann_sha = hashlib.sha256(ann_bytes).hexdigest()
    ev_sha = hashlib.sha256(ev_bytes).hexdigest()
    dataset_sha = hashlib.sha256(
        f"{claims_sha}:{ann_sha}:{ev_sha}".encode("utf-8")
    ).hexdigest()

    manifest = _synthetic_four_source_manifest()
    manifest["hashes"] = {
        "dataset_sha256": dataset_sha,
        "claims_v1_jsonl_sha256": claims_sha,
        "annotations_v1_jsonl_sha256": ann_sha,
        "gold_evidence_passages_v1_jsonl_sha256": ev_sha,
    }
    (manifests_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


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

    fake_results_root = tmp_path / "results"
    monkeypatch.setattr(harness, "RESULTS_ROOT", fake_results_root)
    monkeypatch.setattr(harness, "ISOLATED_QDRANT_DIR", tmp_path / "qdrant")
    # Point DATASET_DIR at a non-existent folder first to prove protected labels are rejected
    # before any dataset access occurs.
    monkeypatch.setattr(harness, "DATASET_DIR", tmp_path / "absent_dataset")

    for label in sorted(expected_protected):
        with pytest.raises(SystemExit, match=f"Refusing to overwrite protected.*{label}"):
            harness.run_evaluation(label, "deberta_fp32", overwrite=True)

    # Also verify non-empty existing results directories are never silently overwritten when overwrite=False.
    existing_run_dir = fake_results_root / "custom_existing_run"
    existing_run_dir.mkdir(parents=True, exist_ok=True)
    existing_marker = existing_run_dir / "verification_metrics.json"
    existing_marker.write_text('{"preserved": true}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing to overwrite existing results directory"):
        harness.run_evaluation("custom_existing_run", "deberta_fp32", overwrite=False)
    assert existing_marker.read_text(encoding="utf-8") == '{"preserved": true}\n'

    exp_cfg = json.loads(EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8"))
    e1a_label = exp_cfg["run_label"]
    assert e1a_label == "e1a_issuer_context_v1"
    assert e1a_label not in harness.PROTECTED_RUN_LABELS

    # Point DATASET_DIR at a temporary synthetic fixture with valid SHA-256 hashes.
    synthetic_dataset_dir = tmp_path / "synthetic_dataset"
    expected_manifest = _write_synthetic_dataset_fixture(synthetic_dataset_dir)
    monkeypatch.setattr(harness, "DATASET_DIR", synthetic_dataset_dir)

    captured_manifests: list[dict[str, Any]] = []
    sentinel_error = RuntimeError("reached_post_guard")

    def _sentinel_ensure_indexed(manifest: dict[str, Any], _qdrant_dir: Path) -> dict[str, Any]:
        captured_manifests.append(manifest)
        raise sentinel_error

    monkeypatch.setattr(harness, "ensure_indexed", _sentinel_ensure_indexed)

    with pytest.raises(RuntimeError, match="reached_post_guard"):
        harness.run_evaluation(
            e1a_label,
            "deberta_fp32",
            overwrite=False,
            enable_issuer_context=True,
            experiment_config_path=str(EXPERIMENT_CONFIG_PATH),
        )
    assert len(captured_manifests) == 1
    assert captured_manifests[0]["dataset_id"] == expected_manifest["dataset_id"]
    assert (fake_results_root / e1a_label).is_dir()


def test_manifest_mapping_builder_and_separate_experiment_config() -> None:
    harness = _load_eval_harness_module()
    manifest = _synthetic_four_source_manifest()
    ctx_map = harness.build_issuer_context_map_from_manifest(manifest)

    assert isinstance(ctx_map, MappingProxyType)
    assert len(ctx_map) == 4
    expected_issuers = {
        ("pdf", "11111111-1111-5111-8111-111111111111"): "Northwind Analytics, Inc.",
        ("pdf", "22222222-2222-5222-8222-222222222222"): "Contoso Cloud Corp.",
        ("pdf", "33333333-3333-5333-8333-333333333333"): "Fabrikam Semiconductors Incorporated",
        ("pdf", "44444444-4444-5444-8444-444444444444"): "Litware Networks, Inc.",
    }
    filenames = {doc["filename"] for doc in manifest["documents"]}
    for key, issuer in expected_issuers.items():
        assert ctx_map[key].issuer == issuer
        assert not ctx_map[key].issuer.lower().endswith(".pdf")
        assert ctx_map[key].issuer not in filenames

    # Mapping and entries are strictly immutable.
    with pytest.raises(TypeError):
        ctx_map[("pdf", "55555555-5555-5555-8555-555555555555")] = object()  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        ctx_map[("pdf", "11111111-1111-5111-8111-111111111111")].issuer = "Mutated Corp."  # type: ignore[misc]

    # Duplicate document_id rejected.
    dup_manifest = {"documents": [manifest["documents"][0], dict(manifest["documents"][0])]}
    with pytest.raises(ValueError, match="Duplicate source metadata"):
        harness.build_issuer_context_map_from_manifest(dup_manifest)

    # Missing or blank publisher rejected (filename must never be used as an issuer fallback).
    for bad_publisher in ("", "   ", None, "   (filed with SEC)"):
        bad_doc = dict(manifest["documents"][0])
        bad_doc["filename"] = "fallback_issuer_10k.pdf"
        bad_doc["publisher"] = bad_publisher
        with pytest.raises(ValueError, match="publisher|empty issuer"):
            harness.build_issuer_context_map_from_manifest({"documents": [bad_doc]})

    # Separate tracked experiment config remains readable and preserves table_windows_v1.
    assert EXPERIMENT_CONFIG_PATH.is_file()
    exp_cfg = json.loads(EXPERIMENT_CONFIG_PATH.read_text(encoding="utf-8"))
    assert exp_cfg["experiment_id"] == "e1a_issuer_context_v1"
    assert exp_cfg["run_label"] == "e1a_issuer_context_v1"
    assert exp_cfg["run_label"] != "table_windows_v1"
    assert exp_cfg["enable_issuer_context"] is True
    assert "filename" in exp_cfg["excluded_fields"]
    assert "table_windows_v1" in exp_cfg["preserve_existing_runs"]


def test_missing_benchmark_dataset_produces_informative_error_without_creating_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_eval_harness_module()
    fake_results_root = tmp_path / "results"
    absent_dataset_dir = tmp_path / "missing_vm_p1_dataset"
    monkeypatch.setattr(harness, "RESULTS_ROOT", fake_results_root)
    monkeypatch.setattr(harness, "DATASET_DIR", absent_dataset_dir)
    monkeypatch.setattr(
        harness,
        "ensure_indexed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ensure_indexed must not run")),
    )

    with pytest.raises(FileNotFoundError, match="benchmark dataset.*missing"):
        harness.run_evaluation("e1a_issuer_context_v1", "deberta_fp32", overwrite=False)
    assert not (fake_results_root / "e1a_issuer_context_v1").exists()

    # Partial dataset (manifest exists, claims file missing) also reports the specific missing file.
    partial_dataset_dir = tmp_path / "partial_dataset"
    _write_synthetic_dataset_fixture(partial_dataset_dir)
    (partial_dataset_dir / "claims" / "claims_v1.jsonl").unlink()
    monkeypatch.setattr(harness, "DATASET_DIR", partial_dataset_dir)

    with pytest.raises(FileNotFoundError, match="claims/claims_v1\\.jsonl"):
        harness.run_evaluation("e1a_issuer_context_v1", "deberta_fp32", overwrite=False)
    assert not (fake_results_root / "e1a_issuer_context_v1").exists()


def test_dataset_sha256_verification_is_enforced_and_not_bypassed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = _load_eval_harness_module()
    fake_results_root = tmp_path / "results"
    monkeypatch.setattr(harness, "RESULTS_ROOT", fake_results_root)
    monkeypatch.setattr(
        harness,
        "ensure_indexed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("ensure_indexed must not run")),
    )

    tamper_targets = (
        ("claims", "claims_v1.jsonl"),
        ("annotations", "annotations_v1.jsonl"),
        ("evidence", "gold_evidence_passages_v1.jsonl"),
    )
    for idx, (subdir, filename) in enumerate(tamper_targets):
        dataset_dir = tmp_path / f"tampered_{idx}"
        _write_synthetic_dataset_fixture(dataset_dir)
        target_file = dataset_dir / subdir / filename
        target_file.write_text(
            target_file.read_text(encoding="utf-8") + '{"tampered": true}\n',
            encoding="utf-8",
        )
        monkeypatch.setattr(harness, "DATASET_DIR", dataset_dir)

        with pytest.raises(ValueError, match="SHA-256"):
            harness.run_evaluation(f"tampered_run_{idx}", "deberta_fp32", overwrite=False)
        assert not (fake_results_root / f"tampered_run_{idx}").exists()
