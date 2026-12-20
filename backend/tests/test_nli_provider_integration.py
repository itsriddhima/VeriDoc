"""Opt-in real-runtime integration tests for CrossEncoderNLIProvider on ONNX Runtime CPU.

Enable explicitly with:
    VERIDOC_RUN_NLI_INTEGRATION=1

Note:
The three smoke examples below verify runtime integration, tensor shapes,
numerical normalization, and determinism only. They are NOT a model-quality
evaluation; model selection belongs to M1.3 held-out labelled evaluation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import time

import psutil
import pytest

from app.core.config import settings
from app.schemas.verification import (
    NLI_SCORE_SUM_TOLERANCE,
    ClaimVerificationResult,
    EvidenceItem,
    NLILabel,
    Verdict,
)
from app.services.nli_provider import (
    CrossEncoderNLIProvider,
    NLIInputError,
    NLIModelLoadError,
)
from app.services.vector_store import RetrievedPassage


pytestmark = pytest.mark.skipif(
    os.getenv("VERIDOC_RUN_NLI_INTEGRATION") != "1",
    reason="Set VERIDOC_RUN_NLI_INTEGRATION=1 to run real ONNX Runtime NLI integration tests.",
)

EXPECTED_MINILM_MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"
EXPECTED_MINILM_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
EXPECTED_MINILM_SHA256 = (
    "807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3"
)
EXPECTED_MINILM_COMPANION_SHA256 = {
    "config.json": "8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3",
    "tokenizer.json": "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6",
    "tokenizer_config.json": "e06f5c3c435fc0255b08b5574cd574eec685390f60c85b27f83d785eb8ecaaa1",
}

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SMOKE_CASES_PATH = _REPO_ROOT / "benchmarks" / "config" / "nli_smoke_cases.json"


def _make_evidence(text: str, chunk_index: int) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type="pdf",
            source_id="integration-doc",
            chunk_index=chunk_index,
            score=0.9,
            locator_type="page",
            locator={"page_number": 1},
        )
    )


def test_real_minilm_onnx_metadata_sha256_and_revision_verification():
    assert settings.nli_model_id == EXPECTED_MINILM_MODEL_ID
    assert settings.nli_model_revision == EXPECTED_MINILM_REVISION
    assert settings.nli_onnx_sha256 == EXPECTED_MINILM_SHA256
    assert settings.nli_expected_file_sha256 == EXPECTED_MINILM_COMPANION_SHA256

    bad_sha_provider = CrossEncoderNLIProvider(expected_sha256="0" * 64)
    with pytest.raises(NLIModelLoadError, match="SHA-256 mismatch"):
        bad_sha_provider.evaluate("The museum opened in 1924.", [_make_evidence("Fact.", 0)])

    bad_companion_provider = CrossEncoderNLIProvider(
        expected_file_sha256={"tokenizer.json": "0" * 64}
    )
    with pytest.raises(NLIModelLoadError, match="tokenizer.json"):
        bad_companion_provider.evaluate(
            "The museum opened in 1924.", [_make_evidence("Fact.", 0)]
        )

    provider = CrossEncoderNLIProvider()
    results = provider.evaluate(
        "The museum opened in 1924.",
        [_make_evidence("The museum opened in 1924.", 0)],
    )
    assert len(results) == 1

    runtime = provider._runtime
    assert runtime is not None
    assert runtime.effective_max_length == 512
    assert runtime.pad_token_id == 1
    assert runtime.accepts_token_type_ids is False
    assert runtime.output_name == "logits"
    assert "CPUExecutionProvider" in runtime.session.get_providers()
    assert [inp.name for inp in runtime.session.get_inputs()] == [
        "input_ids",
        "attention_mask",
    ]


def test_real_minilm_onnx_smoke_categories_determinism_and_contract_integration(
    record_property,
):
    process = psutil.Process()
    rss_before_mb = process.memory_info().rss / (1024 * 1024)

    provider = CrossEncoderNLIProvider()

    # Runtime smoke pairs (NOT model-quality evaluation):
    # Premise = evidence, Hypothesis = claim.
    if _SMOKE_CASES_PATH.is_file():
        smoke_cases = json.loads(_SMOKE_CASES_PATH.read_text(encoding="utf-8"))
    else:
        smoke_cases = [
            {
                "case_id": "museum-opening-date",
                "premise": "The museum opened in 1924.",
                "hypothesis": "The museum opened in 1924.",
            },
            {
                "case_id": "different-opening-date",
                "premise": "The museum opened in 1924.",
                "hypothesis": "The museum opened in 1931.",
            },
            {
                "case_id": "museum-roof",
                "premise": "The museum opened in 1924.",
                "hypothesis": "The museum has a glass roof.",
            },
        ]

    expected_by_case = {
        "museum-opening-date": NLILabel.ENTAILMENT,
        "different-opening-date": NLILabel.CONTRADICTION,
        "museum-roof": NLILabel.NEUTRAL,
    }

    latencies_ms: list[float] = []
    peak_rss_mb = rss_before_mb

    for idx, case in enumerate(smoke_cases):
        item = _make_evidence(case["premise"], chunk_index=idx)
        started = time.perf_counter()
        first = provider.evaluate(case["hypothesis"], [item])
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(elapsed_ms)
        peak_rss_mb = max(peak_rss_mb, process.memory_info().rss / (1024 * 1024))

        second = provider.evaluate(case["hypothesis"], [item])
        assert first == second

        result = first[0]
        assert result.evidence_id == item.evidence_id
        assert result.model_id == EXPECTED_MINILM_MODEL_ID
        assert result.model_revision == EXPECTED_MINILM_REVISION
        assert result.predicted_label is expected_by_case[case["case_id"]]

        total = (
            result.scores.entailment
            + result.scores.contradiction
            + result.scores.neutral
        )
        assert abs(total - 1.0) <= NLI_SCORE_SUM_TOLERANCE

        # Multi-item batch integration with ClaimVerificationResult
        claim_result = ClaimVerificationResult(
            claim_text=case["hypothesis"],
            verdict=Verdict.INSUFFICIENT_EVIDENCE,
            evidence=[item],
            nli_results=first,
            has_conflicting_evidence=False,
            reason="runtime_smoke_check",
        )
        assert claim_result.nli_results[0].evidence_id == item.evidence_id

    record_property("nli_smoke_latency_p50_ms", round(statistics.median(latencies_ms), 2))
    record_property("nli_rss_before_mb", round(rss_before_mb, 2))
    record_property("nli_peak_rss_mb", round(peak_rss_mb, 2))


def test_real_minilm_512_token_boundary_accepts_512_and_rejects_513():
    provider = CrossEncoderNLIProvider()
    claim = "The museum opened."
    # Warm up runtime to query exact real tokenizer token counts.
    provider.evaluate(claim, [_make_evidence("Warmup.", 0)])
    runtime = provider._runtime
    assert runtime is not None

    # Build an evidence text whose combined (evidence, claim) encoding is exactly 512 tokens.
    words = ["museum"] * 490
    while len(runtime.tokenizer.encode(" ".join(words), claim).ids) < 512:
        words.append("museum")
    while len(runtime.tokenizer.encode(" ".join(words), claim).ids) > 512:
        words.pop()

    exact_512_text = " ".join(words)
    assert len(runtime.tokenizer.encode(exact_512_text, claim).ids) == 512

    exact_item = _make_evidence(exact_512_text, chunk_index=10)
    ok_results = provider.evaluate(claim, [exact_item])
    assert len(ok_results) == 1
    assert ok_results[0].evidence_id == exact_item.evidence_id

    overflow_513_text = exact_512_text + " museum"
    assert len(runtime.tokenizer.encode(overflow_513_text, claim).ids) == 513
    overflow_item = _make_evidence(overflow_513_text, chunk_index=11)

    with pytest.raises(NLIInputError, match="513 tokens") as exc_info:
        provider.evaluate(claim, [overflow_item])
    assert overflow_item.evidence_id in str(exc_info.value)
