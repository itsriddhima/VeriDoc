"""Local CPU ONNX Runtime Natural Language Inference (NLI) provider.

This module evaluates ``(premise=evidence.text, hypothesis=claim_text)`` pairs
and returns validated ``NLIResult`` objects bound to the existing verification
contracts.

Architectural boundaries:
- NLI scores represent model-estimated premise/hypothesis relationships only,
  never objective factual truth.
- This provider performs NO verdict generation, confidence/verdict thresholding,
  conflict detection, or evidence aggregation.
- Execution, configuration, or input-length failures always raise typed
  ``NLIProviderError`` subclasses and are never converted into
  ``INSUFFICIENT_EVIDENCE``.
- Inputs are never silently truncated. Any pair exceeding the model's effective
  usable sequence limit raises ``NLIInputError`` before inference runs.
- Model loading is strictly local-only (no network downloads during requests),
  lazy on first non-empty ``evaluate()`` call, protected by a double-checked
  lock, and retryable if initialization fails.
- Active inference is serialized via ``threading.Semaphore(1)`` to prevent CPU
  thread oversubscription and multiplied peak memory. Note that a semaphore
  limits active concurrent inference only; it does NOT bound the number of
  waiting callers under sustained overload.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path, PurePosixPath
import threading
from types import MappingProxyType
from typing import Any, Literal, Protocol

from huggingface_hub import snapshot_download
import numpy as np
import onnxruntime as ort
from pydantic import ValidationError
from tokenizers import Tokenizer

from app.core.config import settings
from app.schemas.verification import (
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
)


_REQUIRED_INPUT_NAMES = frozenset({"input_ids", "attention_mask"})
_ALLOWED_INPUT_NAMES = frozenset({"input_ids", "attention_mask", "token_type_ids"})
_EXPECTED_LABEL_KEYS = frozenset({0, 1, 2})
_EXPECTED_LABEL_VALUES = frozenset(
    {NLILabel.ENTAILMENT, NLILabel.CONTRADICTION, NLILabel.NEUTRAL}
)
# Hugging Face tokenizers sometimes encode "unbounded" as a huge sentinel int.
_TOKENIZER_MAX_LEN_SENTINEL = 1_000_000

logger = logging.getLogger(__name__)

ISSUER_CONTEXT_TEMPLATE = "Document issuer: {issuer}\nEvidence: {evidence_text}"
IssuerContextStatus = Literal["applied", "missing", "invalid", "overflow_fallback"]


def _validate_issuer_name(value: Any, name: str = "issuer") -> str:
    """Validate a trusted document issuer name without normalizing it."""
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(
            f"{name} must be a non-empty string without leading or trailing whitespace."
        )
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{name} must not contain control characters or newlines.")
    return value


@dataclass(frozen=True, slots=True)
class SourceIssuerMetadata:
    """Immutable, trusted issuer identity for a single evidence source.

    Intentionally scoped to E1-A: carries only ``(source_type, source_id, issuer)``
    with no fiscal year, reporting period, CIK, or accession number.
    """

    source_type: str
    source_id: str
    issuer: str

    def __post_init__(self) -> None:
        _validate_strict_identifier(self.source_type, "source_type")
        _validate_strict_identifier(self.source_id, "source_id")
        _validate_issuer_name(self.issuer, "issuer")

    @property
    def key(self) -> tuple[str, str]:
        """Strict resolution key: ``(source_type, source_id)``."""
        return (self.source_type, self.source_id)


@dataclass(frozen=True, slots=True)
class IssuerContextEvent:
    """Diagnostic record emitted per evidence item when issuer context is enabled."""

    evidence_id: str
    source_type: str
    source_id: str
    status: IssuerContextStatus
    issuer: str | None = None
    contextual_token_count: int | None = None
    raw_token_count: int | None = None
    effective_max_length: int | None = None


def build_source_issuer_map(
    entries: Sequence[SourceIssuerMetadata],
) -> Mapping[tuple[str, str], SourceIssuerMetadata]:
    """Build an immutable mapping keyed strictly by ``(source_type, source_id)``.

    Rejects non-``SourceIssuerMetadata`` entries and duplicate source keys.
    """
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise ValueError("entries must be a sequence of SourceIssuerMetadata objects.")
    mapping: dict[tuple[str, str], SourceIssuerMetadata] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, SourceIssuerMetadata):
            raise ValueError(
                f"entries[{index}] must be a SourceIssuerMetadata instance, "
                f"got {type(entry).__name__}."
            )
        key = entry.key
        if key in mapping:
            raise ValueError(
                f"Duplicate source metadata entry for key {key!r}."
            )
        mapping[key] = entry
    return MappingProxyType(mapping)


def _validate_source_context_map(
    raw_map: Mapping[tuple[str, str], SourceIssuerMetadata],
) -> Mapping[tuple[str, str], SourceIssuerMetadata]:
    """Validate and freeze a caller-supplied ``(source_type, source_id)`` metadata map."""
    if not isinstance(raw_map, Mapping):
        raise ValueError(
            "source_context_map must be a mapping of (source_type, source_id) "
            "to SourceIssuerMetadata."
        )
    validated: dict[tuple[str, str], SourceIssuerMetadata] = {}
    for key, value in raw_map.items():
        if (
            not isinstance(key, tuple)
            or len(key) != 2
        ):
            raise ValueError(
                f"source_context_map key must be a (source_type, source_id) 2-tuple; got {key!r}."
            )
        source_type, source_id = key
        _validate_strict_identifier(source_type, "source_context_map key source_type")
        _validate_strict_identifier(source_id, "source_context_map key source_id")
        if not isinstance(value, SourceIssuerMetadata):
            raise ValueError(
                f"source_context_map[{key!r}] must be a SourceIssuerMetadata instance, "
                f"got {type(value).__name__}."
            )
        if value.key != key:
            raise ValueError(
                f"source_context_map key {key!r} does not match metadata key {value.key!r}."
            )
        validated[key] = value
    return MappingProxyType(validated)


def format_nli_premise_with_issuer(issuer: str, evidence_text: str) -> str:
    """Format an NLI premise string with a validated trusted issuer header."""
    validated_issuer = _validate_issuer_name(issuer, "issuer")
    return ISSUER_CONTEXT_TEMPLATE.format(
        issuer=validated_issuer,
        evidence_text=evidence_text,
    )


class NLIProviderError(Exception):
    """Base exception for all NLI provider failures. Never converted to a verdict."""


class NLIModelLoadError(NLIProviderError):
    """Raised when local snapshot resolution, integrity, config, or session load fails."""


class NLIInputError(NLIProviderError):
    """Raised when claim/evidence inputs are malformed, exceed pair limits, or overflow max length."""


class NLIInferenceError(NLIProviderError):
    """Raised when tokenization, ONNX execution, output validation, or score construction fails."""


class NLIProvider(Protocol):
    """Protocol for claim-evidence Natural Language Inference providers."""

    @property
    def model_id(self) -> str:
        """Identifier of the NLI model."""
        ...

    @property
    def model_revision(self) -> str:
        """Pinned immutable revision of the NLI model."""
        ...

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        """Evaluate ``(premise=item.text, hypothesis=claim_text)`` for each evidence item."""
        ...


@dataclass(frozen=True)
class _LoadedRuntime:
    """Validated immutable bundle created once upon successful lazy initialization."""

    session: Any
    tokenizer: Any
    label_map: dict[int, NLILabel]
    pad_token_id: int
    effective_max_length: int
    accepts_token_type_ids: bool
    output_name: str


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _validate_strict_identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(
            f"{name} must be a non-empty string without leading or trailing whitespace."
        )
    return value


def _validate_sha256_hex(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a 64-character hex SHA-256 string.")
    normalized = value.strip().lower()
    if (
        value != value.strip()
        or len(normalized) != 64
        or any(ch not in "0123456789abcdef" for ch in normalized)
    ):
        raise ValueError(f"{name} must be a 64-character hex SHA-256 string.")
    return normalized


def _validate_relative_artifact_path(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{name} must be a non-empty relative path.")
    if "\\" in value:
        raise ValueError(f"{name} must use forward-slash relative path separators.")
    if ":" in value:
        raise ValueError(f"{name} must not contain drive qualifiers or colons.")
    posix_path = PurePosixPath(value)
    if posix_path.is_absolute() or ".." in posix_path.parts:
        raise ValueError(f"{name} must be a safe relative path inside the snapshot.")
    return value


def _normalize_label_map(
    raw_map: Mapping[Any, Any],
    *,
    error_cls: type[Exception],
    context: str,
) -> dict[int, NLILabel]:
    if not isinstance(raw_map, Mapping):
        raise error_cls(f"{context} must be a mapping of class index to NLI label.")

    parsed: dict[int, NLILabel] = {}
    for raw_key, raw_label in raw_map.items():
        if isinstance(raw_key, bool):
            raise error_cls(f"{context} contains boolean key {raw_key!r}.")
        if isinstance(raw_key, int):
            index = raw_key
        elif isinstance(raw_key, str) and raw_key.strip().isdigit():
            index = int(raw_key.strip())
        else:
            raise error_cls(f"{context} contains invalid class index {raw_key!r}.")

        if index in parsed:
            raise error_cls(f"{context} contains duplicate class index {index}.")

        if not isinstance(raw_label, str):
            raise error_cls(f"{context} label at index {index} must be a string.")
        try:
            label = NLILabel(raw_label.strip().lower())
        except ValueError as exc:
            raise error_cls(
                f"{context} contains unsupported NLI label {raw_label!r} at index {index}."
            ) from exc
        parsed[index] = label

    if set(parsed.keys()) != _EXPECTED_LABEL_KEYS:
        raise error_cls(
            f"{context} must define exact indices [0, 1, 2]; got {sorted(parsed.keys())}."
        )
    if set(parsed.values()) != _EXPECTED_LABEL_VALUES:
        raise error_cls(
            f"{context} must cover entailment, contradiction, and neutral exactly once."
        )
    return parsed


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_dynamic_dim(dim: Any) -> bool:
    return dim is None or isinstance(dim, str)


def _default_session_factory(onnx_path: Path, num_threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _default_tokenizer_loader(tokenizer_path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(tokenizer_path))


class CrossEncoderNLIProvider:
    """CPU ONNX Runtime cross-encoder NLI provider with strict provenance and validation.

    Concurrency note:
    - Model initialization uses double-checked locking so concurrent first-use
      calls initialize at most one session/tokenizer bundle, while leaving failed
      loads uncached and retryable.
    - Active inference runs under ``threading.Semaphore(1)``. This serializes
      concurrent forward passes on CPU, but does NOT cap the number of callers
      waiting to acquire the semaphore.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        model_revision: str | None = None,
        onnx_filename: str | None = None,
        expected_sha256: str | None = None,
        expected_file_sha256: Mapping[str, str] | None = None,
        expected_labels: Mapping[int | str, str | NLILabel] | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
        num_threads: int | None = None,
        max_pairs: int | None = None,
        snapshot_resolver: Callable[[], Path] | None = None,
        tokenizer_loader: Callable[[Path], Any] | None = None,
        session_factory: Callable[[Path, int], Any] | None = None,
        enable_issuer_context: bool = False,
        source_context_map: Mapping[tuple[str, str], SourceIssuerMetadata] | None = None,
    ) -> None:
        self._model_id = _validate_strict_identifier(
            model_id if model_id is not None else settings.nli_model_id,
            "model_id",
        )
        self._model_revision = _validate_strict_identifier(
            model_revision
            if model_revision is not None
            else settings.nli_model_revision,
            "model_revision",
        )
        self._onnx_filename = _validate_relative_artifact_path(
            onnx_filename if onnx_filename is not None else settings.nli_onnx_filename,
            "onnx_filename",
        )
        self._expected_sha256 = _validate_sha256_hex(
            expected_sha256
            if expected_sha256 is not None
            else settings.nli_onnx_sha256,
            "expected_sha256",
        )
        raw_expected_file_sha256 = (
            expected_file_sha256
            if expected_file_sha256 is not None
            else settings.nli_expected_file_sha256
        )
        if not isinstance(raw_expected_file_sha256, Mapping):
            raise ValueError(
                "expected_file_sha256 must be a mapping of relative path to SHA-256 hex digest."
            )
        self._expected_file_sha256: dict[str, str] = {
            _validate_relative_artifact_path(rel_path, f"expected_file_sha256[{rel_path!r}]"): _validate_sha256_hex(
                digest, f"expected_file_sha256[{rel_path!r}]"
            )
            for rel_path, digest in raw_expected_file_sha256.items()
        }
        raw_expected_labels = (
            expected_labels
            if expected_labels is not None
            else settings.nli_expected_labels
        )
        self._expected_labels = _normalize_label_map(
            raw_expected_labels,
            error_cls=ValueError,
            context="expected_labels",
        )
        self._max_length = _validate_positive_int(
            max_length if max_length is not None else settings.nli_max_length,
            "max_length",
        )
        self._batch_size = _validate_positive_int(
            batch_size if batch_size is not None else settings.nli_batch_size,
            "batch_size",
        )
        self._num_threads = _validate_positive_int(
            num_threads if num_threads is not None else settings.nli_num_threads,
            "num_threads",
        )
        self._max_pairs = _validate_positive_int(
            max_pairs if max_pairs is not None else settings.nli_max_pairs,
            "max_pairs",
        )

        self._snapshot_resolver = snapshot_resolver
        self._tokenizer_loader = tokenizer_loader or _default_tokenizer_loader
        self._session_factory = session_factory or _default_session_factory

        if not isinstance(enable_issuer_context, bool):
            raise ValueError("enable_issuer_context must be a boolean.")
        self._enable_issuer_context = enable_issuer_context
        self._source_context_map: Mapping[tuple[str, str], SourceIssuerMetadata] = (
            _validate_source_context_map(source_context_map)
            if source_context_map is not None
            else MappingProxyType({})
        )
        self._issuer_context_lock = threading.Lock()
        self._issuer_context_events: list[IssuerContextEvent] = []

        self._load_lock = threading.Lock()
        self._infer_semaphore = threading.Semaphore(1)
        self._runtime: _LoadedRuntime | None = None

    @property
    def enable_issuer_context(self) -> bool:
        """Whether optional trusted issuer context injection is enabled."""
        return self._enable_issuer_context

    @property
    def issuer_context_events(self) -> tuple[IssuerContextEvent, ...]:
        """Immutable snapshot of per-item issuer context events recorded so far."""
        with self._issuer_context_lock:
            return tuple(self._issuer_context_events)

    def clear_issuer_context_events(self) -> None:
        """Clear recorded issuer context diagnostic events."""
        with self._issuer_context_lock:
            self._issuer_context_events.clear()

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_revision(self) -> str:
        return self._model_revision

    def evaluate(
        self,
        claim_text: str,
        evidence: Sequence[EvidenceItem],
    ) -> tuple[NLIResult, ...]:
        """Score each evidence item (premise) against ``claim_text`` (hypothesis)."""
        if not isinstance(claim_text, str) or not claim_text.strip():
            raise NLIInputError("claim_text must be a non-empty, non-whitespace string.")

        if isinstance(evidence, (str, bytes)) or not isinstance(evidence, Sequence):
            raise NLIInputError("evidence must be a sequence of EvidenceItem objects.")

        items = list(evidence)
        for index, item in enumerate(items):
            if not isinstance(item, EvidenceItem):
                raise NLIInputError(
                    f"evidence[{index}] must be an EvidenceItem, got {type(item).__name__}."
                )

        if not items:
            return ()

        if len(items) > self._max_pairs:
            raise NLIInputError(
                f"Received {len(items)} evidence items, exceeding max_pairs={self._max_pairs}."
            )

        runtime = self._ensure_loaded()
        encodings, context_events = self._encode_and_validate_pairs(
            runtime=runtime,
            claim_text=claim_text,
            items=items,
            enable_issuer_context=self._enable_issuer_context,
            source_context_map=self._source_context_map,
        )
        with self._infer_semaphore:
            results: list[NLIResult] = []
            for start in range(0, len(items), self._batch_size):
                batch_items = items[start : start + self._batch_size]
                batch_encodings = encodings[start : start + self._batch_size]
                batch_results = self._run_batch(
                    runtime=runtime,
                    batch_items=batch_items,
                    batch_encodings=batch_encodings,
                )
                results.extend(batch_results)

        if context_events:
            with self._issuer_context_lock:
                self._issuer_context_events.extend(context_events)

        return tuple(results)

    def _ensure_loaded(self) -> _LoadedRuntime:
        runtime = self._runtime
        if runtime is not None:
            return runtime

        with self._load_lock:
            runtime = self._runtime
            if runtime is not None:
                return runtime
            loaded = self._load_runtime()
            self._runtime = loaded
            return loaded

    def _resolve_local_snapshot(self) -> Path:
        try:
            if self._snapshot_resolver is not None:
                snapshot_path = Path(self._snapshot_resolver())
            else:
                resolved = snapshot_download(
                    repo_id=self._model_id,
                    revision=self._model_revision,
                    local_files_only=True,
                    allow_patterns=[
                        "config.json",
                        "tokenizer.json",
                        "tokenizer_config.json",
                        self._onnx_filename,
                    ],
                )
                snapshot_path = Path(resolved)
        except NLIModelLoadError:
            raise
        except Exception as exc:
            raise NLIModelLoadError(
                f"Failed to resolve local cached snapshot for '{self._model_id}' "
                f"at revision '{self._model_revision}': {exc}"
            ) from exc

        if not snapshot_path.is_dir():
            raise NLIModelLoadError(
                f"Resolved snapshot path '{snapshot_path}' is not a directory."
            )
        if snapshot_path.name != self._model_revision:
            raise NLIModelLoadError(
                f"Snapshot revision directory '{snapshot_path.name}' does not match "
                f"pinned revision '{self._model_revision}'."
            )
        return snapshot_path

    @staticmethod
    def _resolve_snapshot_file(
        snapshot_path: Path,
        rel_path: str,
        label: str,
    ) -> Path:
        """Resolve a snapshot file while allowing legitimate HF cache blob symlinks.

        Files must resolve inside either the snapshot revision directory itself
        or, for standard Hugging Face Hub cache layouts
        (``<repo_cache>/snapshots/<revision>``), the sibling ``blobs`` directory.
        Any symlink escaping those trusted roots is rejected.
        """
        resolved_snapshot = snapshot_path.resolve()
        allowed_roots = [resolved_snapshot]
        if resolved_snapshot.parent.name == "snapshots":
            blobs_dir = (resolved_snapshot.parent.parent / "blobs").resolve()
            if blobs_dir.is_dir():
                allowed_roots.append(blobs_dir)

        candidate = snapshot_path / rel_path
        resolved_file = candidate.resolve()

        if not any(resolved_file.is_relative_to(root) for root in allowed_roots):
            raise NLIModelLoadError(
                f"Model file '{label}' escapes trusted snapshot cache directory."
            )
        if not resolved_file.is_file():
            raise NLIModelLoadError(
                f"Required model file '{label}' is missing from local snapshot."
            )
        return resolved_file

    def _verify_file_sha256(self, path: Path, expected_sha256: str, label: str) -> None:
        try:
            actual_sha256 = _sha256_file(path)
        except OSError as exc:
            raise NLIModelLoadError(
                f"Failed to hash model artifact '{label}': {exc}"
            ) from exc

        if actual_sha256 != expected_sha256:
            raise NLIModelLoadError(
                f"Model artifact '{label}' SHA-256 mismatch: "
                f"expected '{expected_sha256}', got '{actual_sha256}'."
            )

    def _load_runtime(self) -> _LoadedRuntime:
        snapshot_path = self._resolve_local_snapshot()

        config_path = self._resolve_snapshot_file(
            snapshot_path, "config.json", "config.json"
        )
        tokenizer_path = self._resolve_snapshot_file(
            snapshot_path, "tokenizer.json", "tokenizer.json"
        )
        tokenizer_config_path = self._resolve_snapshot_file(
            snapshot_path, "tokenizer_config.json", "tokenizer_config.json"
        )
        onnx_path = self._resolve_snapshot_file(
            snapshot_path, self._onnx_filename, self._onnx_filename
        )

        self._verify_file_sha256(onnx_path, self._expected_sha256, self._onnx_filename)
        for rel_path, resolved_path in (
            ("config.json", config_path),
            ("tokenizer.json", tokenizer_path),
            ("tokenizer_config.json", tokenizer_config_path),
        ):
            pinned_hash = self._expected_file_sha256.get(rel_path)
            if pinned_hash is not None:
                self._verify_file_sha256(resolved_path, pinned_hash, rel_path)

        config = self._read_json_object(config_path, "config.json")
        tokenizer_config = self._read_json_object(
            tokenizer_config_path,
            "tokenizer_config.json",
        )

        label_map = self._validate_model_labels(config)
        pad_token_id, architectural_limit = self._validate_architecture_limits(config)
        tokenizer_limit = self._validate_tokenizer_limit(tokenizer_config)
        effective_max_length = min(
            self._max_length,
            architectural_limit,
            tokenizer_limit,
        )
        if effective_max_length <= 0:
            raise NLIModelLoadError(
                f"Computed effective_max_length must be positive, got {effective_max_length}."
            )

        try:
            tokenizer = self._tokenizer_loader(tokenizer_path)
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except Exception as exc:
            raise NLIModelLoadError(
                f"Failed to initialize tokenizer from '{tokenizer_path}': {exc}"
            ) from exc

        try:
            session = self._session_factory(onnx_path, self._num_threads)
        except Exception as exc:
            raise NLIModelLoadError(
                f"Failed to initialize ONNX Runtime session from '{onnx_path}': {exc}"
            ) from exc

        accepts_token_type_ids, output_name = self._validate_session_metadata(session)

        return _LoadedRuntime(
            session=session,
            tokenizer=tokenizer,
            label_map=label_map,
            pad_token_id=pad_token_id,
            effective_max_length=effective_max_length,
            accepts_token_type_ids=accepts_token_type_ids,
            output_name=output_name,
        )

    @staticmethod
    def _read_json_object(path: Path, label: str) -> dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise NLIModelLoadError(f"Failed to parse {label}: {exc}") from exc
        if not isinstance(data, dict):
            raise NLIModelLoadError(f"{label} must contain a JSON object.")
        return data

    def _validate_model_labels(self, config: dict[str, Any]) -> dict[int, NLILabel]:
        if "num_labels" in config:
            num_labels = config["num_labels"]
            if isinstance(num_labels, bool) or num_labels != 3:
                raise NLIModelLoadError(
                    f"Model config num_labels must be 3, got {num_labels!r}."
                )

        if "id2label" not in config:
            raise NLIModelLoadError("Model config is missing required 'id2label' map.")

        observed = _normalize_label_map(
            config["id2label"],
            error_cls=NLIModelLoadError,
            context="Model config id2label",
        )

        if "label2id" in config:
            raw_l2i = config["label2id"]
            if not isinstance(raw_l2i, Mapping):
                raise NLIModelLoadError("Model config 'label2id' must be a JSON object.")
            inverted: dict[int, NLILabel] = {}
            for raw_label, raw_idx in raw_l2i.items():
                if (
                    not isinstance(raw_label, str)
                    or isinstance(raw_idx, bool)
                    or not isinstance(raw_idx, int)
                ):
                    raise NLIModelLoadError(
                        "Model config 'label2id' contains invalid entries."
                    )
                try:
                    label = NLILabel(raw_label.strip().lower())
                except ValueError as exc:
                    raise NLIModelLoadError(
                        f"Model config 'label2id' contains unsupported label {raw_label!r}."
                    ) from exc
                inverted[raw_idx] = label
            if inverted != observed:
                raise NLIModelLoadError(
                    "Model config 'label2id' is inconsistent with 'id2label'."
                )

        if observed != self._expected_labels:
            raise NLIModelLoadError(
                f"Model config id2label {observed} does not match pinned "
                f"expected_labels {self._expected_labels}."
            )
        return observed

    @staticmethod
    def _validate_architecture_limits(config: dict[str, Any]) -> tuple[int, int]:
        pad_token_id = config.get("pad_token_id")
        if (
            isinstance(pad_token_id, bool)
            or not isinstance(pad_token_id, int)
            or pad_token_id < 0
        ):
            raise NLIModelLoadError(
                f"Model config 'pad_token_id' must be a non-negative integer, got {pad_token_id!r}."
            )

        max_pos = config.get("max_position_embeddings")
        if isinstance(max_pos, bool) or not isinstance(max_pos, int) or max_pos <= 0:
            raise NLIModelLoadError(
                "Model config 'max_position_embeddings' must be a positive integer."
            )

        model_type = config.get("model_type")
        if not isinstance(model_type, str) or not model_type.strip():
            raise NLIModelLoadError("Model config is missing a valid 'model_type'.")

        normalized_type = model_type.strip().lower()
        if normalized_type in {"roberta", "xlm-roberta"}:
            # RoBERTa reserves positions 0..pad_token_id for padding offset.
            usable_limit = max_pos - (pad_token_id + 1)
        elif normalized_type in {"deberta-v2", "deberta", "bert"}:
            usable_limit = max_pos
        else:
            raise NLIModelLoadError(
                f"Unsupported NLI model_type {model_type!r}; cannot establish safe sequence limit."
            )

        if usable_limit <= 0:
            raise NLIModelLoadError(
                f"Invalid architectural sequence limit {usable_limit} for model_type={model_type!r}."
            )
        return pad_token_id, usable_limit

    @staticmethod
    def _validate_tokenizer_limit(tokenizer_config: dict[str, Any]) -> int:
        tok_max = tokenizer_config.get("model_max_length")
        if isinstance(tok_max, bool) or not isinstance(tok_max, int) or tok_max <= 0:
            raise NLIModelLoadError(
                f"tokenizer_config.json 'model_max_length' must be a positive integer, got {tok_max!r}."
            )
        if tok_max >= _TOKENIZER_MAX_LEN_SENTINEL:
            return _TOKENIZER_MAX_LEN_SENTINEL
        return tok_max

    @staticmethod
    def _validate_session_metadata(session: Any) -> tuple[bool, str]:
        get_providers = getattr(session, "get_providers", None)
        if callable(get_providers):
            providers = get_providers()
            if "CPUExecutionProvider" not in providers:
                raise NLIModelLoadError(
                    f"ONNX Runtime session lacks CPUExecutionProvider; got {providers!r}."
                )

        try:
            inputs = list(session.get_inputs())
            outputs = list(session.get_outputs())
        except Exception as exc:
            raise NLIModelLoadError(
                f"Failed to inspect ONNX session tensor metadata: {exc}"
            ) from exc

        input_by_name = {inp.name: inp for inp in inputs}
        if len(input_by_name) != len(inputs):
            raise NLIModelLoadError("ONNX session declares duplicate input tensor names.")

        input_names = set(input_by_name.keys())
        missing_inputs = _REQUIRED_INPUT_NAMES - input_names
        if missing_inputs:
            raise NLIModelLoadError(
                f"ONNX session is missing required input tensor(s): {sorted(missing_inputs)}."
            )
        unexpected_inputs = input_names - _ALLOWED_INPUT_NAMES
        if unexpected_inputs:
            raise NLIModelLoadError(
                f"ONNX session declares unsupported input tensor(s): {sorted(unexpected_inputs)}."
            )

        for name, meta in input_by_name.items():
            if meta.type != "tensor(int64)":
                raise NLIModelLoadError(
                    f"ONNX input '{name}' must have type 'tensor(int64)', got {meta.type!r}."
                )
            shape = meta.shape
            if (
                not isinstance(shape, (list, tuple))
                or len(shape) != 2
                or not _is_dynamic_dim(shape[0])
                or not _is_dynamic_dim(shape[1])
            ):
                raise NLIModelLoadError(
                    f"ONNX input '{name}' must have dynamic 2D [batch, sequence] shape, got {shape!r}."
                )

        if len(outputs) != 1:
            raise NLIModelLoadError(
                f"ONNX session must declare exactly 1 output tensor, got {len(outputs)}."
            )
        output_meta = outputs[0]
        if output_meta.type not in {"tensor(float)", "tensor(float64)"}:
            raise NLIModelLoadError(
                f"ONNX output '{output_meta.name}' must be floating-point, got {output_meta.type!r}."
            )
        out_shape = output_meta.shape
        if (
            not isinstance(out_shape, (list, tuple))
            or len(out_shape) != 2
            or not _is_dynamic_dim(out_shape[0])
            or isinstance(out_shape[1], bool)
            or out_shape[1] != 3
        ):
            raise NLIModelLoadError(
                f"ONNX output '{output_meta.name}' must have shape [batch, 3], got {out_shape!r}."
            )

        return ("token_type_ids" in input_names), output_meta.name

    @staticmethod
    def _encode_single_pair(
        *,
        runtime: _LoadedRuntime,
        premise_text: str,
        claim_text: str,
        pair_index: int,
        evidence_id: str,
    ) -> tuple[Any, int]:
        try:
            # Fixed NLI semantics: Premise = evidence text (optionally with trusted
            # issuer header when enabled), Hypothesis = claim text.
            encoding = runtime.tokenizer.encode(premise_text, claim_text)
        except Exception as exc:
            raise NLIInferenceError(
                f"Tokenizer failed on pair index {pair_index} "
                f"(evidence_id='{evidence_id}'): {exc}"
            ) from exc

        ids = getattr(encoding, "ids", None)
        attention_mask = getattr(encoding, "attention_mask", None)
        if not isinstance(ids, (list, tuple)) or not isinstance(
            attention_mask, (list, tuple)
        ):
            raise NLIInferenceError(
                "Tokenizer encoding is missing valid 'ids' or 'attention_mask' sequences."
            )
        token_count = len(ids)
        if token_count == 0 or len(attention_mask) != token_count:
            raise NLIInferenceError(
                f"Tokenizer produced invalid token/mask lengths ({token_count}, {len(attention_mask)})."
            )
        return encoding, token_count

    @staticmethod
    def _resolve_issuer_for_item(
        item: EvidenceItem,
        source_context_map: Mapping[tuple[str, str], SourceIssuerMetadata],
    ) -> tuple[str | None, IssuerContextStatus]:
        """Resolve trusted issuer metadata strictly by ``(source_type, source_id)``."""
        key = (item.source_type, item.source_id)
        if key not in source_context_map:
            return None, "missing"
        entry = source_context_map[key]
        if not isinstance(entry, SourceIssuerMetadata) or entry.key != key:
            logger.warning(
                "Invalid issuer metadata entry for source key %r (evidence_id=%s); falling back to raw evidence.",
                key,
                item.evidence_id,
            )
            return None, "invalid"
        try:
            issuer = _validate_issuer_name(entry.issuer, "issuer")
        except ValueError:
            logger.warning(
                "Invalid issuer value for source key %r (evidence_id=%s); falling back to raw evidence.",
                key,
                item.evidence_id,
            )
            return None, "invalid"
        return issuer, "applied"

    @classmethod
    def _encode_and_validate_pairs(
        cls,
        *,
        runtime: _LoadedRuntime,
        claim_text: str,
        items: Sequence[EvidenceItem],
        enable_issuer_context: bool = False,
        source_context_map: Mapping[tuple[str, str], SourceIssuerMetadata] | None = None,
    ) -> tuple[list[Any], list[IssuerContextEvent]]:
        encodings: list[Any] = []
        events: list[IssuerContextEvent] = []
        context_map = source_context_map if source_context_map is not None else MappingProxyType({})

        for pair_index, item in enumerate(items):
            if not enable_issuer_context:
                encoding, token_count = cls._encode_single_pair(
                    runtime=runtime,
                    premise_text=item.text,
                    claim_text=claim_text,
                    pair_index=pair_index,
                    evidence_id=item.evidence_id,
                )
                if token_count > runtime.effective_max_length:
                    raise NLIInputError(
                        f"NLI input pair at index {pair_index} "
                        f"(evidence_id='{item.evidence_id}') has {token_count} tokens, "
                        f"exceeding maximum allowed length {runtime.effective_max_length}. "
                        "Truncation is not permitted."
                    )
                encodings.append(encoding)
                continue

            issuer, status = cls._resolve_issuer_for_item(item, context_map)
            if issuer is None:
                encoding, raw_token_count = cls._encode_single_pair(
                    runtime=runtime,
                    premise_text=item.text,
                    claim_text=claim_text,
                    pair_index=pair_index,
                    evidence_id=item.evidence_id,
                )
                if raw_token_count > runtime.effective_max_length:
                    raise NLIInputError(
                        f"NLI input pair at index {pair_index} "
                        f"(evidence_id='{item.evidence_id}') has {raw_token_count} tokens, "
                        f"exceeding maximum allowed length {runtime.effective_max_length}. "
                        "Truncation is not permitted."
                    )
                events.append(
                    IssuerContextEvent(
                        evidence_id=item.evidence_id,
                        source_type=item.source_type,
                        source_id=item.source_id,
                        status=status,
                        raw_token_count=raw_token_count,
                        effective_max_length=runtime.effective_max_length,
                    )
                )
                encodings.append(encoding)
                continue

            contextual_premise = format_nli_premise_with_issuer(issuer, item.text)
            ctx_encoding, ctx_token_count = cls._encode_single_pair(
                runtime=runtime,
                premise_text=contextual_premise,
                claim_text=claim_text,
                pair_index=pair_index,
                evidence_id=item.evidence_id,
            )
            if ctx_token_count <= runtime.effective_max_length:
                events.append(
                    IssuerContextEvent(
                        evidence_id=item.evidence_id,
                        source_type=item.source_type,
                        source_id=item.source_id,
                        status="applied",
                        issuer=issuer,
                        contextual_token_count=ctx_token_count,
                        effective_max_length=runtime.effective_max_length,
                    )
                )
                encodings.append(ctx_encoding)
                continue

            # Context pushed pair over the token limit: fall back to raw evidence
            # without silent truncation and record the omission only if raw fits.
            raw_encoding, raw_token_count = cls._encode_single_pair(
                runtime=runtime,
                premise_text=item.text,
                claim_text=claim_text,
                pair_index=pair_index,
                evidence_id=item.evidence_id,
            )
            if raw_token_count > runtime.effective_max_length:
                raise NLIInputError(
                    f"NLI input pair at index {pair_index} "
                    f"(evidence_id='{item.evidence_id}') has {raw_token_count} tokens, "
                    f"exceeding maximum allowed length {runtime.effective_max_length}. "
                    "Truncation is not permitted."
                )
            events.append(
                IssuerContextEvent(
                    evidence_id=item.evidence_id,
                    source_type=item.source_type,
                    source_id=item.source_id,
                    status="overflow_fallback",
                    issuer=issuer,
                    contextual_token_count=ctx_token_count,
                    raw_token_count=raw_token_count,
                    effective_max_length=runtime.effective_max_length,
                )
            )
            logger.warning(
                "Issuer context caused token overflow for evidence_id=%s (%d > %d); "
                "falling back to raw evidence (%d tokens).",
                item.evidence_id,
                ctx_token_count,
                runtime.effective_max_length,
                raw_token_count,
            )
            encodings.append(raw_encoding)

        return encodings, events

    def _run_batch(
        self,
        *,
        runtime: _LoadedRuntime,
        batch_items: Sequence[EvidenceItem],
        batch_encodings: Sequence[Any],
    ) -> list[NLIResult]:
        batch_len = len(batch_items)
        max_seq_len = max(len(enc.ids) for enc in batch_encodings)

        input_ids = np.full(
            (batch_len, max_seq_len),
            runtime.pad_token_id,
            dtype=np.int64,
        )
        attention_mask = np.zeros((batch_len, max_seq_len), dtype=np.int64)
        token_type_ids = (
            np.zeros((batch_len, max_seq_len), dtype=np.int64)
            if runtime.accepts_token_type_ids
            else None
        )

        for row_idx, enc in enumerate(batch_encodings):
            seq_len = len(enc.ids)
            input_ids[row_idx, :seq_len] = enc.ids
            attention_mask[row_idx, :seq_len] = enc.attention_mask
            if token_type_ids is not None:
                type_ids = getattr(enc, "type_ids", None)
                if not isinstance(type_ids, (list, tuple)) or len(type_ids) != seq_len:
                    raise NLIInferenceError(
                        "Tokenizer encoding is missing aligned 'type_ids' required by session."
                    )
                token_type_ids[row_idx, :seq_len] = type_ids

        feed: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if token_type_ids is not None:
            feed["token_type_ids"] = token_type_ids

        try:
            raw_outputs = runtime.session.run([runtime.output_name], feed)
        except Exception as exc:
            raise NLIInferenceError(
                f"ONNX Runtime inference failed for model '{self._model_id}': {exc}"
            ) from exc

        if not isinstance(raw_outputs, (list, tuple)) or len(raw_outputs) != 1:
            raise NLIInferenceError(
                "ONNX Runtime session returned an unexpected number of output tensors."
            )

        logits = np.asarray(raw_outputs[0])
        if (
            logits.ndim != 2
            or logits.shape != (batch_len, 3)
            or not np.issubdtype(logits.dtype, np.floating)
        ):
            raise NLIInferenceError(
                f"Expected floating-point logits of shape ({batch_len}, 3), "
                f"got shape={logits.shape} dtype={logits.dtype}."
            )

        if not bool(np.all(np.isfinite(logits))):
            raise NLIInferenceError("ONNX Runtime returned non-finite NLI logits.")

        # Numerically stable float64 softmax applied exactly once to raw logits.
        logits_f64 = logits.astype(np.float64, copy=False)
        shifted = logits_f64 - np.max(logits_f64, axis=-1, keepdims=True)
        exp_scores = np.exp(shifted)
        denominators = np.sum(exp_scores, axis=-1, keepdims=True)
        if not bool(np.all(np.isfinite(denominators))) or bool(np.any(denominators <= 0.0)):
            raise NLIInferenceError("Softmax normalization produced an invalid denominator.")
        probabilities = exp_scores / denominators
        if not bool(np.all(np.isfinite(probabilities))):
            raise NLIInferenceError("Softmax normalization produced non-finite probabilities.")

        batch_results: list[NLIResult] = []
        for row_idx, item in enumerate(batch_items):
            mapped_scores = {
                runtime.label_map[col_idx].value: float(probabilities[row_idx, col_idx])
                for col_idx in range(3)
            }
            try:
                scores = NLIScores(**mapped_scores)
                result = NLIResult(
                    evidence_id=item.evidence_id,
                    scores=scores,
                    predicted_label=scores.predicted_label(),
                    model_id=self._model_id,
                    model_revision=self._model_revision,
                )
            except (ValidationError, ValueError) as exc:
                raise NLIInferenceError(
                    f"NLI contract validation failed for evidence_id='{item.evidence_id}': {exc}"
                ) from exc
            batch_results.append(result)

        return batch_results
