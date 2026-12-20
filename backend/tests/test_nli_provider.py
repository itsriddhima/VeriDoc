"""Unit tests for CrossEncoderNLIProvider using fake tokenizer and ONNX sessions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from pydantic import ValidationError
import pytest

from app.core.config import Settings
from app.schemas.verification import (
    ClaimVerificationResult,
    EvidenceItem,
    NLILabel,
    NLIScores,
    Verdict,
)
from app.services import nli_provider as nli_module
from app.services.nli_provider import (
    CrossEncoderNLIProvider,
    NLIInferenceError,
    NLIInputError,
    NLIModelLoadError,
    NLIProviderError,
)
from app.services.vector_store import RetrievedPassage


TEST_MODEL_ID = "cross-encoder/nli-MiniLM2-L6-H768"
TEST_REVISION = "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d"
FAKE_ONNX_BYTES = b"fake-onnx-model-payload"
FAKE_ONNX_SHA256 = hashlib.sha256(FAKE_ONNX_BYTES).hexdigest()


@dataclass
class FakeTensorMeta:
    name: str
    type: str
    shape: list[Any]


@dataclass
class FakeEncoding:
    ids: list[int]
    attention_mask: list[int]
    type_ids: list[int]


class FakeTokenizer:
    """Deterministic whitespace-token fake verifying no_truncation/no_padding and pair order."""

    def __init__(self) -> None:
        self.no_truncation_called = False
        self.no_padding_called = False
        self.calls: list[tuple[str, str]] = []

    def no_truncation(self) -> None:
        self.no_truncation_called = True

    def no_padding(self) -> None:
        self.no_padding_called = True

    def encode(self, premise: str, hypothesis: str) -> FakeEncoding:
        self.calls.append((premise, hypothesis))
        # Mimic RoBERTa pair special tokens: <s> premise </s></s> hypothesis </s> (4 specials)
        p_tokens = [10 + idx for idx, _ in enumerate(premise.split())]
        h_tokens = [100 + idx for idx, _ in enumerate(hypothesis.split())]
        ids = [0] + p_tokens + [2, 2] + h_tokens + [2]
        mask = [1] * len(ids)
        type_ids = [0] * (1 + len(p_tokens) + 2) + [1] * (len(h_tokens) + 1)
        return FakeEncoding(ids=ids, attention_mask=mask, type_ids=type_ids)


class FakeSession:
    """Configurable fake ONNX Runtime InferenceSession."""

    def __init__(
        self,
        *,
        inputs: list[FakeTensorMeta] | None = None,
        outputs: list[FakeTensorMeta] | None = None,
        providers: list[str] | None = None,
        run_fn=None,
    ) -> None:
        self._inputs = (
            inputs
            if inputs is not None
            else [
                FakeTensorMeta("input_ids", "tensor(int64)", ["batch_size", "sequence_length"]),
                FakeTensorMeta(
                    "attention_mask", "tensor(int64)", ["batch_size", "sequence_length"]
                ),
            ]
        )
        self._outputs = (
            outputs
            if outputs is not None
            else [FakeTensorMeta("logits", "tensor(float)", ["batch_size", 3])]
        )
        self._providers = providers if providers is not None else ["CPUExecutionProvider"]
        self._run_fn = run_fn
        self.run_calls: list[tuple[list[str], dict[str, np.ndarray]]] = []

    def get_providers(self) -> list[str]:
        return list(self._providers)

    def get_inputs(self) -> list[FakeTensorMeta]:
        return list(self._inputs)

    def get_outputs(self) -> list[FakeTensorMeta]:
        return list(self._outputs)

    def run(
        self,
        output_names: list[str],
        feed: dict[str, np.ndarray],
    ) -> list[np.ndarray]:
        copied_feed = {k: v.copy() for k, v in feed.items()}
        self.run_calls.append((list(output_names), copied_feed))
        if self._run_fn is not None:
            return self._run_fn(output_names, copied_feed)
        batch_size = feed["input_ids"].shape[0]
        # Default raw logits favoring index 1 (entailment in MiniLM default map).
        row = np.array([-2.0, 4.0, -1.0], dtype=np.float32)
        return [np.tile(row, (batch_size, 1))]


def _make_evidence(
    text: str = "The museum opened in 1924.",
    *,
    chunk_index: int = 0,
    source_id: str = "doc-1",
) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type="pdf",
            source_id=source_id,
            chunk_index=chunk_index,
            score=0.85,
            locator_type="page",
            locator={"page_number": 1},
        )
    )


def _write_snapshot(
    base_dir: Path,
    *,
    revision: str = TEST_REVISION,
    config_overrides: dict[str, Any] | None = None,
    tokenizer_config_overrides: dict[str, Any] | None = None,
    onnx_bytes: bytes = FAKE_ONNX_BYTES,
) -> Path:
    snap = base_dir / revision
    (snap / "onnx").mkdir(parents=True, exist_ok=True)

    config: dict[str, Any] = {
        "model_type": "roberta",
        "max_position_embeddings": 514,
        "pad_token_id": 1,
        "id2label": {"0": "contradiction", "1": "entailment", "2": "neutral"},
        "label2id": {"contradiction": 0, "entailment": 1, "neutral": 2},
    }
    if config_overrides:
        config.update(config_overrides)

    tok_config: dict[str, Any] = {"model_max_length": 512}
    if tokenizer_config_overrides:
        tok_config.update(tokenizer_config_overrides)

    (snap / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    (snap / "tokenizer_config.json").write_text(json.dumps(tok_config), encoding="utf-8")
    (snap / "onnx" / "model.onnx").write_bytes(onnx_bytes)
    return snap


def _snapshot_file_hashes(snap: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((snap / name).read_bytes()).hexdigest()
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json")
    }


def _build_provider(
    tmp_path: Path,
    *,
    tokenizer: FakeTokenizer | None = None,
    session: FakeSession | None = None,
    config_overrides: dict[str, Any] | None = None,
    tokenizer_config_overrides: dict[str, Any] | None = None,
    onnx_bytes: bytes = FAKE_ONNX_BYTES,
    revision_dir_name: str = TEST_REVISION,
    **provider_kwargs: Any,
) -> tuple[CrossEncoderNLIProvider, FakeTokenizer, FakeSession]:
    snap = _write_snapshot(
        tmp_path,
        revision=revision_dir_name,
        config_overrides=config_overrides,
        tokenizer_config_overrides=tokenizer_config_overrides,
        onnx_bytes=onnx_bytes,
    )
    tok = tokenizer or FakeTokenizer()
    sess = session or FakeSession()

    kwargs: dict[str, Any] = {
        "model_id": TEST_MODEL_ID,
        "model_revision": TEST_REVISION,
        "expected_sha256": FAKE_ONNX_SHA256,
        "expected_file_sha256": _snapshot_file_hashes(snap),
        "snapshot_resolver": lambda: snap,
        "tokenizer_loader": lambda _p: tok,
        "session_factory": lambda _p, _threads: sess,
    }
    kwargs.update(provider_kwargs)
    provider = CrossEncoderNLIProvider(**kwargs)
    return provider, tok, sess


# ---------------------------------------------------------------------------
# Premise / hypothesis semantics & text preservation
# ---------------------------------------------------------------------------


def test_premise_is_evidence_and_hypothesis_is_claim_with_exact_text_preserved(tmp_path):
    provider, tok, sess = _build_provider(tmp_path)
    evidence_text = "  The museum opened in 1924.\n"
    claim_text = " The museum opened in 1924. "
    item = _make_evidence(text=evidence_text)

    results = provider.evaluate(claim_text, [item])

    assert tok.no_truncation_called is True
    assert tok.no_padding_called is True
    assert tok.calls == [(evidence_text, claim_text)]
    assert len(sess.run_calls) == 1
    output_names, feed = sess.run_calls[0]
    assert output_names == ["logits"]
    assert set(feed.keys()) == {"input_ids", "attention_mask"}
    assert "token_type_ids" not in feed

    assert isinstance(results, tuple)
    assert len(results) == 1
    assert results[0].evidence_id == item.evidence_id
    assert results[0].predicted_label is NLILabel.ENTAILMENT
    assert results[0].model_id == TEST_MODEL_ID
    assert results[0].model_revision == TEST_REVISION


def test_supplies_token_type_ids_only_when_session_declares_it(tmp_path):
    sess = FakeSession(
        inputs=[
            FakeTensorMeta("input_ids", "tensor(int64)", ["batch_size", "sequence_length"]),
            FakeTensorMeta("attention_mask", "tensor(int64)", ["batch_size", "sequence_length"]),
            FakeTensorMeta("token_type_ids", "tensor(int64)", ["batch_size", "sequence_length"]),
        ]
    )
    provider, _, _ = _build_provider(tmp_path, session=sess)

    provider.evaluate("The museum opened.", [_make_evidence()])

    _, feed = sess.run_calls[0]
    assert set(feed.keys()) == {"input_ids", "attention_mask", "token_type_ids"}
    assert feed["token_type_ids"].dtype == np.int64


# ---------------------------------------------------------------------------
# Label mapping & invalid label configurations
# ---------------------------------------------------------------------------


def test_permuted_label_mapping_maps_probabilities_accurately(tmp_path):
    permuted = {0: "entailment", 1: "neutral", 2: "contradiction"}
    sess = FakeSession(
        run_fn=lambda _o, _f: [np.array([[0.0, 0.0, 5.0]], dtype=np.float32)]
    )
    provider, _, _ = _build_provider(
        tmp_path,
        session=sess,
        config_overrides={
            "id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"},
            "label2id": {"entailment": 0, "neutral": 1, "contradiction": 2},
        },
        expected_labels=permuted,
    )

    result = provider.evaluate("Claim.", [_make_evidence()])[0]

    assert result.predicted_label is NLILabel.CONTRADICTION
    assert result.scores.contradiction > 0.98
    assert result.scores.entailment == pytest.approx(result.scores.neutral)


@pytest.mark.parametrize(
    "bad_config",
    [
        {"id2label": {"0": "contradiction", "1": "entailment"}},  # missing neutral
        {
            "id2label": {
                "0": "contradiction",
                "1": "entailment",
                "2": "neutral",
                "3": "other",
            }
        },  # extra label
        {"id2label": {"0": "contradiction", "1": "entailment", "2": "unknown"}},
        {"num_labels": 2},
        {"num_labels": True},
        {
            "label2id": {"contradiction": 1, "entailment": 0, "neutral": 2}
        },  # mismatches id2label
        {
            "id2label": {"0": "entailment", "1": "contradiction", "2": "neutral"},
            "label2id": {"entailment": 0, "contradiction": 1, "neutral": 2},
        },  # mismatches pinned expected_labels
    ],
)
def test_rejects_invalid_or_mismatched_model_label_configs(tmp_path, bad_config):
    provider, _, _ = _build_provider(tmp_path, config_overrides=bad_config)
    with pytest.raises(NLIModelLoadError):
        provider.evaluate("Claim.", [_make_evidence()])


# ---------------------------------------------------------------------------
# Revision, SHA-256, and session tensor metadata validation
# ---------------------------------------------------------------------------


def test_rejects_revision_mismatch(tmp_path):
    provider, _, _ = _build_provider(tmp_path, revision_dir_name="wrong-revision-dir")
    with pytest.raises(NLIModelLoadError, match="does not match pinned revision"):
        provider.evaluate("Claim.", [_make_evidence()])


def test_rejects_sha256_mismatch(tmp_path):
    provider, _, _ = _build_provider(tmp_path, onnx_bytes=b"tampered-onnx-bytes")
    with pytest.raises(NLIModelLoadError, match="SHA-256 mismatch"):
        provider.evaluate("Claim.", [_make_evidence()])


def test_rejects_missing_required_snapshot_file(tmp_path):
    provider, _, _ = _build_provider(tmp_path)
    (tmp_path / TEST_REVISION / "tokenizer.json").unlink()
    with pytest.raises(NLIModelLoadError, match="tokenizer.json"):
        provider.evaluate("Claim.", [_make_evidence()])


@pytest.mark.parametrize(
    "bad_onnx_path",
    ["../escape.onnx", "/abs/model.onnx", r"onnx\model.onnx", "C:model.onnx"],
)
def test_rejects_unsafe_onnx_relative_path(bad_onnx_path):
    with pytest.raises(ValueError, match="onnx_filename"):
        CrossEncoderNLIProvider(onnx_filename=bad_onnx_path)


@pytest.mark.parametrize(
    "bad_session",
    [
        FakeSession(inputs=[FakeTensorMeta("input_ids", "tensor(int64)", ["b", "s"])]),
        FakeSession(
            inputs=[
                FakeTensorMeta("input_ids", "tensor(int64)", ["b", "s"]),
                FakeTensorMeta("attention_mask", "tensor(int64)", ["b", "s"]),
                FakeTensorMeta("position_ids", "tensor(int64)", ["b", "s"]),
            ]
        ),
        FakeSession(
            inputs=[
                FakeTensorMeta("input_ids", "tensor(int32)", ["b", "s"]),
                FakeTensorMeta("attention_mask", "tensor(int64)", ["b", "s"]),
            ]
        ),
        FakeSession(
            inputs=[
                FakeTensorMeta("input_ids", "tensor(int64)", [1, 128]),
                FakeTensorMeta("attention_mask", "tensor(int64)", ["b", "s"]),
            ]
        ),
        FakeSession(outputs=[]),
        FakeSession(outputs=[FakeTensorMeta("logits", "tensor(int64)", ["b", 3])]),
        FakeSession(outputs=[FakeTensorMeta("logits", "tensor(float)", ["b", 2])]),
        FakeSession(providers=["CUDAExecutionProvider"]),
    ],
)
def test_rejects_incompatible_onnx_session_metadata(tmp_path, bad_session):
    provider, _, _ = _build_provider(tmp_path, session=bad_session)
    with pytest.raises(NLIModelLoadError):
        provider.evaluate("Claim.", [_make_evidence()])


# ---------------------------------------------------------------------------
# Empty inputs, pair-count limits, and sequence-length boundaries
# ---------------------------------------------------------------------------


def test_empty_evidence_returns_empty_tuple_without_loading_model():
    load_called = False

    def fail_resolver() -> Path:
        nonlocal load_called
        load_called = True
        raise AssertionError("Model must not load for empty evidence.")

    provider = CrossEncoderNLIProvider(snapshot_resolver=fail_resolver)
    assert provider.evaluate("Valid claim.", []) == ()
    assert load_called is False


@pytest.mark.parametrize("bad_claim", ["", "   ", "\n\t", None, 123])
def test_rejects_empty_or_invalid_claim_even_when_evidence_is_empty(bad_claim):
    provider = CrossEncoderNLIProvider(
        snapshot_resolver=lambda: (_ for _ in ()).throw(AssertionError("should not load"))
    )
    with pytest.raises(NLIInputError, match="claim_text"):
        provider.evaluate(bad_claim, [])  # type: ignore[arg-type]


def test_enforces_max_pairs_without_loading_model():
    provider = CrossEncoderNLIProvider(
        max_pairs=2,
        snapshot_resolver=lambda: (_ for _ in ()).throw(AssertionError("should not load")),
    )
    items = [_make_evidence(chunk_index=i) for i in range(3)]
    with pytest.raises(NLIInputError, match="max_pairs=2"):
        provider.evaluate("Claim.", items)


def test_roberta_512_token_boundary_and_overflow_rejection(tmp_path):
    # RoBERTa max_position_embeddings=514, pad_token_id=1 -> usable limit 512.
    # FakeTokenizer adds 4 special tokens: p_words + h_words + 4 == total_tokens.
    provider, _, sess = _build_provider(tmp_path)

    # Exact 512 tokens: 500 evidence words + 8 claim words + 4 specials = 512.
    claim_8 = " ".join(f"c{i}" for i in range(8))
    ev_500 = _make_evidence(" ".join(f"e{i}" for i in range(500)), chunk_index=0)
    results = provider.evaluate(claim_8, [ev_500])
    assert len(results) == 1
    assert sess.run_calls[0][1]["input_ids"].shape == (1, 512)

    # 513 tokens via oversized evidence (501 + 8 + 4 = 513) -> NLIInputError, no new run call.
    ev_501 = _make_evidence(" ".join(f"e{i}" for i in range(501)), chunk_index=1)
    with pytest.raises(NLIInputError) as exc_info:
        provider.evaluate(claim_8, [ev_501])
    msg = str(exc_info.value)
    assert "index 0" in msg
    assert ev_501.evidence_id in msg
    assert "513 tokens" in msg
    assert "512" in msg
    assert len(sess.run_calls) == 1

    # 513 tokens via oversized claim alone (1 + 508 + 4 = 513) -> NLIInputError.
    claim_508 = " ".join(f"c{i}" for i in range(508))
    ev_1 = _make_evidence("word", chunk_index=2)
    with pytest.raises(NLIInputError, match="513 tokens"):
        provider.evaluate(claim_508, [ev_1])
    assert len(sess.run_calls) == 1


def test_combined_overflow_in_second_batch_aborts_before_first_batch_runs(tmp_path):
    provider, _, sess = _build_provider(tmp_path, max_length=20, batch_size=2)
    claim = " ".join(f"c{i}" for i in range(6))  # 6 words
    ok_1 = _make_evidence(" ".join(f"e{i}" for i in range(5)), chunk_index=0)  # 5+6+4=15 <= 20
    ok_2 = _make_evidence(" ".join(f"e{i}" for i in range(5)), chunk_index=1)  # 15 <= 20
    overflow_3 = _make_evidence(
        " ".join(f"e{i}" for i in range(11)), chunk_index=2
    )  # 11+6+4=21 > 20

    with pytest.raises(NLIInputError) as exc_info:
        provider.evaluate(claim, [ok_1, ok_2, overflow_3])

    assert "index 2" in str(exc_info.value)
    assert overflow_3.evidence_id in str(exc_info.value)
    assert sess.run_calls == []


def test_rejects_unknown_model_type(tmp_path):
    provider, _, _ = _build_provider(
        tmp_path,
        config_overrides={"model_type": "gpt2"},
    )
    with pytest.raises(NLIModelLoadError, match="Unsupported NLI model_type"):
        provider.evaluate("Claim.", [_make_evidence()])


# ---------------------------------------------------------------------------
# Batching, padding, input order, and all-or-nothing failure
# ---------------------------------------------------------------------------


def test_batches_preserve_exact_order_and_pad_with_configured_pad_token_id(tmp_path):
    def run_fn(_output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        # Produce distinct logits per row based on unpadded length (sum of attention_mask).
        lengths = feed["attention_mask"].sum(axis=1)
        out = np.zeros((len(lengths), 3), dtype=np.float32)
        for row_idx, seq_len in enumerate(lengths):
            cls_idx = int(seq_len) % 3
            out[row_idx, cls_idx] = 5.0
        return [out]

    sess = FakeSession(run_fn=run_fn)
    provider, _, _ = _build_provider(tmp_path, session=sess, batch_size=8)

    items = [
        _make_evidence(" ".join(["word"] * (idx + 1)), chunk_index=idx)
        for idx in range(17)
    ]
    results = provider.evaluate("Claim text.", items)

    assert len(sess.run_calls) == 3
    assert [call[1]["input_ids"].shape[0] for call in sess.run_calls] == [8, 8, 1]

    # Verify RoBERTa pad_token_id == 1 was used for shorter rows in batch 0.
    batch0_ids = sess.run_calls[0][1]["input_ids"]
    batch0_mask = sess.run_calls[0][1]["attention_mask"]
    assert np.all(batch0_ids[batch0_mask == 0] == 1)

    assert [r.evidence_id for r in results] == [item.evidence_id for item in items]


def test_batch_failure_is_all_or_nothing_and_chains_cause(tmp_path):
    calls = 0

    def failing_on_second_batch(_out, _feed):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("ORT kernel failure on batch 2")
        return [np.tile(np.array([0.0, 3.0, 0.0], dtype=np.float32), (2, 1))]

    sess = FakeSession(run_fn=failing_on_second_batch)
    provider, _, _ = _build_provider(tmp_path, session=sess, batch_size=2)
    items = [_make_evidence(chunk_index=i) for i in range(4)]

    with pytest.raises(NLIInferenceError, match="ORT kernel failure") as exc_info:
        provider.evaluate("Claim.", items)

    assert isinstance(exc_info.value.__cause__, RuntimeError)


# ---------------------------------------------------------------------------
# Output validation, full-precision probabilities, ties, contract errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_output",
    [
        np.array([1.0, 2.0, 3.0], dtype=np.float32),  # 1D
        np.array([[1.0, 2.0]], dtype=np.float32),  # wrong class count
        np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32),  # 4 classes
        np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], dtype=np.float32),  # wrong batch len
        np.array([[1, 2, 3]], dtype=np.int64),  # non-float dtype
        np.array([[math.nan, 0.0, 1.0]], dtype=np.float32),
        np.array([[math.inf, 0.0, 1.0]], dtype=np.float32),
        np.array([[-math.inf, 0.0, 1.0]], dtype=np.float32),
    ],
)
def test_rejects_invalid_or_non_finite_logits(tmp_path, bad_output):
    sess = FakeSession(run_fn=lambda _o, _f: [bad_output])
    provider, _, _ = _build_provider(tmp_path, session=sess)

    with pytest.raises(NLIInferenceError):
        provider.evaluate("Claim.", [_make_evidence()])


def test_probabilities_are_full_precision_float64_softmax_and_ties_delegate_to_contract(
    tmp_path,
):
    # Equal logits -> exact 1/3 probabilities (not rounded to 6 decimals) -> neutral tie-break.
    sess = FakeSession(
        run_fn=lambda _o, _f: [np.array([[2.5, 2.5, 2.5]], dtype=np.float32)]
    )
    provider, _, _ = _build_provider(tmp_path, session=sess)

    result = provider.evaluate("Claim.", [_make_evidence()])[0]

    assert result.predicted_label is NLILabel.NEUTRAL
    assert result.scores.entailment == pytest.approx(1.0 / 3.0, rel=0, abs=1e-15)
    assert round(result.scores.entailment, 6) != result.scores.entailment


def test_contract_validation_error_is_wrapped_in_nli_inference_error_with_cause(
    tmp_path,
    monkeypatch,
):
    provider, _, _ = _build_provider(tmp_path)

    def broken_scores(**_kwargs):
        # Force a real Pydantic ValidationError from NLIScores.
        return NLIScores(entailment=0.9, contradiction=0.9, neutral=0.9)

    monkeypatch.setattr(nli_module, "NLIScores", broken_scores)

    with pytest.raises(NLIInferenceError, match="contract validation failed") as exc_info:
        provider.evaluate("Claim.", [_make_evidence()])

    assert isinstance(exc_info.value.__cause__, ValidationError)
    assert issubclass(NLIInferenceError, NLIProviderError)


# ---------------------------------------------------------------------------
# Lazy loading, retry on failure, concurrent init, serialized inference
# ---------------------------------------------------------------------------


def test_lazy_loading_and_retry_after_failed_initialization(tmp_path):
    snap = _write_snapshot(tmp_path)
    attempts = 0
    should_fail = True
    tok = FakeTokenizer()
    sess = FakeSession()

    def flaky_session_factory(_path: Path, _threads: int) -> FakeSession:
        nonlocal attempts
        attempts += 1
        if should_fail:
            raise OSError("transient disk error")
        return sess

    provider = CrossEncoderNLIProvider(
        model_id=TEST_MODEL_ID,
        model_revision=TEST_REVISION,
        expected_sha256=FAKE_ONNX_SHA256,
        expected_file_sha256=_snapshot_file_hashes(snap),
        snapshot_resolver=lambda: snap,
        tokenizer_loader=lambda _p: tok,
        session_factory=flaky_session_factory,
    )

    # Not loaded at construction time.
    assert attempts == 0

    with pytest.raises(NLIModelLoadError, match="transient disk error") as exc_info:
        provider.evaluate("Claim.", [_make_evidence()])
    assert isinstance(exc_info.value.__cause__, OSError)
    assert attempts == 1

    # Retry succeeds and caches the loaded session for subsequent calls.
    should_fail = False
    first_ok = provider.evaluate("Claim.", [_make_evidence()])
    second_ok = provider.evaluate("Claim.", [_make_evidence()])
    assert len(first_ok) == 1
    assert len(second_ok) == 1
    assert attempts == 2


def test_concurrent_first_use_creates_exactly_one_session(tmp_path):
    snap = _write_snapshot(tmp_path)
    init_count = 0
    init_lock = threading.Lock()

    def slow_session_factory(_path: Path, _threads: int) -> FakeSession:
        nonlocal init_count
        time.sleep(0.05)
        with init_lock:
            init_count += 1
        return FakeSession()

    provider = CrossEncoderNLIProvider(
        model_id=TEST_MODEL_ID,
        model_revision=TEST_REVISION,
        expected_sha256=FAKE_ONNX_SHA256,
        expected_file_sha256=_snapshot_file_hashes(snap),
        snapshot_resolver=lambda: snap,
        tokenizer_loader=lambda _p: FakeTokenizer(),
        session_factory=slow_session_factory,
    )

    worker_count = 6
    barrier = threading.Barrier(worker_count)
    outputs: list[tuple] = []
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        item = _make_evidence(chunk_index=idx)
        barrier.wait(timeout=5.0)
        try:
            res = provider.evaluate("Concurrent claim.", [item])
            outputs.append(res)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    assert len(outputs) == worker_count
    assert init_count == 1


def test_active_inference_is_serialized_across_concurrent_callers(tmp_path):
    active = 0
    max_active = 0
    guard = threading.Lock()

    def tracked_run(_out, feed):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.03)
            batch_len = feed["input_ids"].shape[0]
            return [np.tile(np.array([0.0, 3.0, 0.0], dtype=np.float32), (batch_len, 1))]
        finally:
            with guard:
                active -= 1

    sess = FakeSession(run_fn=tracked_run)
    provider, _, _ = _build_provider(tmp_path, session=sess)
    # Pre-warm load so threads race strictly on inference.
    provider.evaluate("Warmup.", [_make_evidence()])

    worker_count = 4
    barrier = threading.Barrier(worker_count)
    errors: list[BaseException] = []

    def worker(idx: int) -> None:
        item = _make_evidence(chunk_index=idx)
        barrier.wait(timeout=5.0)
        try:
            provider.evaluate("Claim.", [item])
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(worker_count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    assert max_active == 1


# ---------------------------------------------------------------------------
# Integration with ClaimVerificationResult
# ---------------------------------------------------------------------------


def test_outputs_integrate_cleanly_with_claim_verification_result(tmp_path):
    provider, _, _ = _build_provider(tmp_path)
    evidence_items = [
        _make_evidence("Passage one.", chunk_index=0),
        _make_evidence("Passage two.", chunk_index=1),
    ]
    nli_results = provider.evaluate("The museum opened in 1924.", evidence_items)

    verification_result = ClaimVerificationResult(
        claim_text="The museum opened in 1924.",
        verdict=Verdict.SUPPORTED,
        evidence=evidence_items,
        nli_results=nli_results,
        has_conflicting_evidence=False,
        reason="smoke_contract_integration",
    )

    assert verification_result.nli_results == nli_results
    assert len(verification_result.evidence) == 2


# ---------------------------------------------------------------------------
# Audit hardening: symlinks, companion hashes, config validation, edge cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing_rel",
    ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model.onnx"],
)
def test_rejects_missing_required_file_parametrized(tmp_path, missing_rel):
    provider, _, _ = _build_provider(tmp_path)
    (tmp_path / TEST_REVISION / missing_rel).unlink()
    with pytest.raises(NLIModelLoadError, match=missing_rel):
        provider.evaluate("Claim.", [_make_evidence()])


@pytest.mark.parametrize(
    "tampered_rel",
    ["config.json", "tokenizer.json", "tokenizer_config.json"],
)
def test_rejects_tampered_companion_file_sha256(tmp_path, tampered_rel):
    provider, _, _ = _build_provider(tmp_path)
    target = tmp_path / TEST_REVISION / tampered_rel
    target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(NLIModelLoadError, match="SHA-256 mismatch"):
        provider.evaluate("Claim.", [_make_evidence()])


def test_allows_legitimate_hf_cache_blob_symlink(tmp_path, monkeypatch):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    blobs_dir = repo_cache / "blobs"
    snapshots_dir = repo_cache / "snapshots"
    blobs_dir.mkdir(parents=True)
    snap = _write_snapshot(snapshots_dir)

    blob_file = blobs_dir / "onnx_blob_hash"
    blob_file.write_bytes(FAKE_ONNX_BYTES)
    onnx_link = snap / "onnx" / "model.onnx"

    # Simulate a snapshot-to-blobs symlink cleanly across platforms (including
    # Windows environments without symlink creation privileges).
    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == onnx_link:
            return orig_resolve(blob_file, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    resolved = CrossEncoderNLIProvider._resolve_snapshot_file(
        snap, "onnx/model.onnx", "onnx/model.onnx"
    )
    assert resolved == orig_resolve(blob_file)


@pytest.mark.parametrize(
    "escaped_rel",
    ["config.json", "tokenizer.json", "tokenizer_config.json", "onnx/model.onnx"],
)
def test_rejects_symlink_escape_outside_trusted_cache(tmp_path, monkeypatch, escaped_rel):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    (repo_cache / "blobs").mkdir(parents=True)
    snapshots_dir = repo_cache / "snapshots"
    snap = _write_snapshot(snapshots_dir)

    outside_file = tmp_path / "outside_secret.bin"
    outside_file.write_bytes(b"outside")
    target = snap / escaped_rel

    orig_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self == target:
            return orig_resolve(outside_file, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    with pytest.raises(NLIModelLoadError, match="escapes trusted snapshot cache"):
        CrossEncoderNLIProvider._resolve_snapshot_file(snap, escaped_rel, escaped_rel)


@pytest.mark.parametrize(
    "bad_evidence",
    [
        "plain string",
        b"raw bytes",
        {"not": "a sequence"},
        (item for item in ()),
    ],
)
def test_rejects_invalid_evidence_container_types(bad_evidence):
    provider = CrossEncoderNLIProvider(
        snapshot_resolver=lambda: (_ for _ in ()).throw(AssertionError("should not load"))
    )
    with pytest.raises(NLIInputError, match="sequence of EvidenceItem"):
        provider.evaluate("Valid claim.", bad_evidence)  # type: ignore[arg-type]


@pytest.mark.parametrize("filename", ["config.json", "tokenizer_config.json"])
@pytest.mark.parametrize("raw_content", ["{not-valid-json", "[]"])
def test_rejects_malformed_or_non_object_json_configs(tmp_path, filename, raw_content):
    snap = _write_snapshot(tmp_path)
    (snap / filename).write_text(raw_content, encoding="utf-8")
    provider = CrossEncoderNLIProvider(
        model_id=TEST_MODEL_ID,
        model_revision=TEST_REVISION,
        expected_sha256=FAKE_ONNX_SHA256,
        expected_file_sha256=_snapshot_file_hashes(snap),
        snapshot_resolver=lambda: snap,
        tokenizer_loader=lambda _p: FakeTokenizer(),
        session_factory=lambda _p, _t: FakeSession(),
    )
    with pytest.raises(NLIModelLoadError, match=filename):
        provider.evaluate("Claim.", [_make_evidence()])


def test_tokenizer_max_length_sentinel_is_clamped_to_architectural_limit(tmp_path):
    provider, _, sess = _build_provider(
        tmp_path,
        tokenizer_config_overrides={
            "model_max_length": 1000000000000000019884624838656
        },
    )
    # RoBERTa max_position_embeddings=514, pad_token_id=1 -> architectural limit 512.
    claim = " ".join(f"c{i}" for i in range(8))
    ev_500 = _make_evidence(" ".join(f"e{i}" for i in range(500)), chunk_index=0)
    results = provider.evaluate(claim, [ev_500])
    assert len(results) == 1
    assert sess.run_calls[0][1]["input_ids"].shape == (1, 512)

    ev_501 = _make_evidence(" ".join(f"e{i}" for i in range(501)), chunk_index=1)
    with pytest.raises(NLIInputError, match="513 tokens"):
        provider.evaluate(claim, [ev_501])


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("nli_max_length", 0),
        ("nli_max_length", -1),
        ("nli_max_length", True),
        ("nli_batch_size", 0),
        ("nli_batch_size", -5),
        ("nli_batch_size", False),
        ("nli_num_threads", 0),
        ("nli_num_threads", -2),
        ("nli_num_threads", True),
        ("nli_max_pairs", 0),
        ("nli_max_pairs", -10),
        ("nli_max_pairs", True),
        ("nli_onnx_sha256", "not-a-sha"),
        ("nli_onnx_sha256", " " + "a" * 64),
        ("nli_onnx_sha256", "z" * 64),
        ("nli_expected_file_sha256", {"config.json": "short"}),
        ("nli_expected_file_sha256", {"../evil.json": "a" * 64}),
        ("nli_expected_file_sha256", {"/abs/config.json": "a" * 64}),
        ("nli_expected_file_sha256", {"C:config.json": "a" * 64}),
        ("nli_expected_file_sha256", {r"sub\config.json": "a" * 64}),
        ("nli_expected_file_sha256", {"unexpected.json": "a" * 64}),
        ("nli_expected_file_sha256", {"onnx/model.onnx": "a" * 64}),
        ("nli_expected_file_sha256", ["not-a-mapping"]),
    ],
)
def test_settings_reject_invalid_nli_configuration(field_name, bad_value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field_name: bad_value})


def test_settings_accept_valid_companion_hash_mapping_and_env_strings(monkeypatch):
    valid_map = {
        "config.json": "A" * 64,
        "tokenizer.json": "b" * 64,
        "tokenizer_config.json": "c" * 64,
    }
    monkeypatch.setenv("VERIDOC_NLI_MAX_LENGTH", "256")
    monkeypatch.setenv("VERIDOC_NLI_BATCH_SIZE", "8")
    monkeypatch.setenv("VERIDOC_NLI_NUM_THREADS", "2")
    monkeypatch.setenv("VERIDOC_NLI_MAX_PAIRS", "10")
    s = Settings(_env_file=None, nli_expected_file_sha256=valid_map)
    assert s.nli_max_length == 256
    assert s.nli_batch_size == 8
    assert s.nli_num_threads == 2
    assert s.nli_max_pairs == 10
    assert s.nli_expected_file_sha256 == {
        "config.json": "a" * 64,
        "tokenizer.json": "b" * 64,
        "tokenizer_config.json": "c" * 64,
    }


# ---------------------------------------------------------------------------
# Real filesystem symlink tests (explicitly skipped when OS denies symlinks)
# ---------------------------------------------------------------------------


def _create_symlink_or_skip(target: Path, link_path: Path, *, target_is_directory: bool = False) -> None:
    try:
        os.symlink(target, link_path, target_is_directory=target_is_directory)
    except OSError as exc:
        pytest.skip(f"OS does not permit creating filesystem symlinks: {exc}")


def test_real_symlink_to_hf_cache_blobs_is_allowed(tmp_path):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    blobs_dir = repo_cache / "blobs"
    snapshots_dir = repo_cache / "snapshots"
    blobs_dir.mkdir(parents=True)
    snap = _write_snapshot(snapshots_dir)

    blob_file = blobs_dir / "real_onnx_blob"
    blob_file.write_bytes(FAKE_ONNX_BYTES)
    onnx_link = snap / "onnx" / "model.onnx"
    onnx_link.unlink()
    _create_symlink_or_skip(blob_file, onnx_link)

    assert onnx_link.is_symlink()
    resolved = CrossEncoderNLIProvider._resolve_snapshot_file(
        snap, "onnx/model.onnx", "onnx/model.onnx"
    )
    assert resolved == blob_file.resolve()


def test_real_symlink_escaping_trusted_cache_is_rejected(tmp_path):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    (repo_cache / "blobs").mkdir(parents=True)
    snap = _write_snapshot(repo_cache / "snapshots")

    outside_file = tmp_path / "outside.bin"
    outside_file.write_bytes(b"outside")
    tok_link = snap / "tokenizer.json"
    tok_link.unlink()
    _create_symlink_or_skip(outside_file, tok_link)

    assert tok_link.is_symlink()
    with pytest.raises(NLIModelLoadError, match="escapes trusted snapshot cache"):
        CrossEncoderNLIProvider._resolve_snapshot_file(
            snap, "tokenizer.json", "tokenizer.json"
        )


def test_real_symlink_to_other_revision_is_rejected(tmp_path):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    (repo_cache / "blobs").mkdir(parents=True)
    snapshots_dir = repo_cache / "snapshots"
    snap = _write_snapshot(snapshots_dir, revision=TEST_REVISION)
    other_snap = _write_snapshot(snapshots_dir, revision="other_revision_sha")

    target_other = other_snap / "config.json"
    cfg_link = snap / "config.json"
    cfg_link.unlink()
    _create_symlink_or_skip(target_other, cfg_link)

    assert cfg_link.is_symlink()
    with pytest.raises(NLIModelLoadError, match="escapes trusted snapshot cache"):
        CrossEncoderNLIProvider._resolve_snapshot_file(
            snap, "config.json", "config.json"
        )


def test_real_symlink_to_missing_target_is_rejected(tmp_path):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    blobs_dir = repo_cache / "blobs"
    blobs_dir.mkdir(parents=True)
    snap = _write_snapshot(repo_cache / "snapshots")

    missing_blob = blobs_dir / "nonexistent_blob"
    cfg_link = snap / "config.json"
    cfg_link.unlink()
    _create_symlink_or_skip(missing_blob, cfg_link)

    assert cfg_link.is_symlink()
    with pytest.raises(NLIModelLoadError, match="missing from local snapshot"):
        CrossEncoderNLIProvider._resolve_snapshot_file(
            snap, "config.json", "config.json"
        )


def test_real_symlink_to_directory_is_rejected(tmp_path):
    repo_cache = tmp_path / "models--cross-encoder--nli-MiniLM2-L6-H768"
    blobs_dir = repo_cache / "blobs"
    blob_subdir = blobs_dir / "some_dir"
    blob_subdir.mkdir(parents=True)
    snap = _write_snapshot(repo_cache / "snapshots")

    cfg_link = snap / "config.json"
    cfg_link.unlink()
    _create_symlink_or_skip(blob_subdir, cfg_link, target_is_directory=True)

    assert cfg_link.is_symlink()
    with pytest.raises(NLIModelLoadError, match="missing from local snapshot"):
        CrossEncoderNLIProvider._resolve_snapshot_file(
            snap, "config.json", "config.json"
        )
