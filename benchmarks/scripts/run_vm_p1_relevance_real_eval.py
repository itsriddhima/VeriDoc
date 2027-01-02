"""Isolated Real-World Evaluation Harness for VM-P1-RELEVANCE-01 (vm_p1_relevance_real_v1).

Strictly separated from the historical 60-claim synthetic benchmark, Exp02, P0, and P1.
Never opens or modifies `backend/data/qdrant` or `backend/data/veridoc.db`.

Usage:
    backend\\.venv\\Scripts\\python.exe benchmarks/scripts/run_vm_p1_relevance_real_eval.py --run-label baseline
    backend\\.venv\\Scripts\\python.exe benchmarks/scripts/run_vm_p1_relevance_real_eval.py --run-label updated
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

DATASET_DIR = REPO_ROOT / "benchmarks" / "datasets" / "vm_p1_relevance_real_v1"
RESULTS_ROOT = REPO_ROOT / "benchmarks" / "results" / "vm_p1_relevance_real_v1"
ISOLATED_QDRANT_DIR = REPO_ROOT / "benchmarks" / "scratch" / "vm_p1_relevance_real_v1_qdrant"
COLLECTION_NAME = "veridoc_real_v1_chunks"

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "deberta_fp32": {
        "alias": "deberta_v3_base_mfa_fp32",
        "model_id": "Xenova/DeBERTa-v3-base-mnli-fever-anli",
        "model_revision": "72a1ce83a0144efaf828b3c3844320a61197a53d",
        "onnx_filename": "onnx/model.onnx",
        "expected_sha256": "e57f99375329a2318d9cf67ef683e6cfcc8c3e57f313ab2f2809e0a2c93fdad4",
        "expected_file_sha256": {
            "config.json": "4a5f8b1df58dba69e3588255c297e6ad1a70dc8b6312990959f3a3032c892738",
            "tokenizer.json": "a86f883318afa11c8c10466f1bf4efaeb6ded28a52cbe57217a8fa0d0a2a87df",
            "tokenizer_config.json": "d8d3bb123b99317634d5ee3d1d2d8b2ddb01510a0654687fc2639a5347a7291f",
        },
        "expected_labels": {0: "entailment", 1: "neutral", 2: "contradiction"},
    },
    "minilm": {
        "alias": "minilm_l6_fp32",
        "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
        "model_revision": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",
        "onnx_filename": "onnx/model.onnx",
        "expected_sha256": "807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3",
        "expected_file_sha256": {
            "config.json": "8b0e41caff7567c0f53e6983f35591c3dec59507c9173ab125c5823394fb57f3",
            "tokenizer.json": "82139106e603ee4e1d5bc99d056ccbed5a92bc24848b1b5a7137c26e00d0dbf6",
            "tokenizer_config.json": "e06f5c3c435fc0255b08b5574cd574eec685390f60c85b27f83d785eb8ecaaa1",
        },
        "expected_labels": {0: "contradiction", 1: "entailment", 2: "neutral"},
    },
}

LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")
PROTECTED_RUN_LABELS = frozenset(
    {
        "table_windows_v1",
        "baseline",
        "c1_zero_df_entity_clamp_v1",
        "retrieval_fullpool_v1",
    }
)
_PUBLISHER_SUFFIX_MARKER = " (filed with "


def _extract_issuer_from_publisher(publisher: Any, doc_key: str) -> str:
    """Extract canonical issuer name from the frozen manifest ``publisher`` field.

    Never reads user-supplied or manifest filenames.
    """
    if not isinstance(publisher, str) or not publisher.strip():
        raise ValueError(f"[{doc_key}] Manifest 'publisher' must be a non-empty string.")
    issuer = publisher.split(_PUBLISHER_SUFFIX_MARKER, 1)[0].strip()
    if not issuer:
        raise ValueError(f"[{doc_key}] Extracted empty issuer from publisher={publisher!r}.")
    return issuer


def build_issuer_context_map_from_manifest(
    manifest: dict[str, Any],
) -> Mapping[tuple[str, str], Any]:
    """Build an immutable ``(source_type, source_id) -> SourceIssuerMetadata`` map.

    Strictly scoped to E1-A: maps only ``("pdf", document_id) -> issuer`` from
    the validated benchmark manifest ``publisher`` field. Excludes fiscal year,
    reporting period, CIK, accession number, and filenames.
    """
    from app.services.nli_provider import SourceIssuerMetadata, build_source_issuer_map

    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Manifest 'documents' must be a non-empty list.")

    entries: list[SourceIssuerMetadata] = []
    for index, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise ValueError(f"Manifest documents[{index}] must be a JSON object.")
        doc_key = str(doc.get("doc_key") or f"index={index}")
        document_id = doc.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"[{doc_key}] Manifest 'document_id' must be a non-empty string.")
        issuer = _extract_issuer_from_publisher(doc.get("publisher"), doc_key)
        entries.append(
            SourceIssuerMetadata(
                source_type="pdf",
                source_id=document_id,
                issuer=issuer,
            )
        )
    return build_source_issuer_map(entries)


def _summarize_issuer_context_events(events: Sequence[Any]) -> dict[str, Any]:
    counts: dict[str, int] = {
        "applied": 0,
        "missing": 0,
        "invalid": 0,
        "overflow_fallback": 0,
    }
    for ev in events:
        if ev.status in counts:
            counts[ev.status] += 1
    return {
        "total_events": len(events),
        "counts": counts,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_dataset(
    dataset_dir: Path,
) -> tuple[dict[str, Any], Path, Path, Path, Path]:
    """Verify benchmark dataset availability and frozen SHA-256 integrity hashes."""
    manifest_path = dataset_dir / "manifests" / "dataset_manifest.json"
    claims_path = dataset_dir / "claims" / "claims_v1.jsonl"
    ann_path = dataset_dir / "annotations" / "annotations_v1.jsonl"
    ev_path = dataset_dir / "evidence" / "gold_evidence_passages_v1.jsonl"

    required_files = (
        ("manifests/dataset_manifest.json", manifest_path),
        ("claims/claims_v1.jsonl", claims_path),
        ("annotations/annotations_v1.jsonl", ann_path),
        ("evidence/gold_evidence_passages_v1.jsonl", ev_path),
    )
    missing = [rel for rel, path in required_files if not path.is_file()]
    if not dataset_dir.is_dir() or missing:
        missing_detail = ", ".join(missing) if missing else str(dataset_dir)
        raise FileNotFoundError(
            f"Required benchmark dataset at '{dataset_dir}' is missing or incomplete "
            f"(missing: {missing_detail}). Private/local benchmark datasets are excluded from "
            f"the public repository; place the dataset under '{dataset_dir}' before running evaluation."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest.get("hashes")
    if not isinstance(hashes, dict):
        raise ValueError(
            f"Dataset manifest '{manifest_path}' is missing a valid 'hashes' SHA-256 mapping."
        )

    hash_checks = (
        ("claims_v1_jsonl_sha256", "claims/claims_v1.jsonl", claims_path),
        ("annotations_v1_jsonl_sha256", "annotations/annotations_v1.jsonl", ann_path),
        (
            "gold_evidence_passages_v1_jsonl_sha256",
            "evidence/gold_evidence_passages_v1.jsonl",
            ev_path,
        ),
    )
    for hash_key, rel_label, file_path in hash_checks:
        expected_sha = hashes.get(hash_key)
        if not isinstance(expected_sha, str) or not expected_sha.strip():
            raise ValueError(
                f"Dataset manifest '{manifest_path}' is missing required SHA-256 key '{hash_key}'."
            )
        actual_sha = sha256_file(file_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Dataset SHA-256 integrity check failed for '{rel_label}': "
                f"expected {expected_sha}, got {actual_sha}."
            )

    return manifest, manifest_path, claims_path, ann_path, ev_path


def git_sha() -> str:
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def norm_ws(text: str) -> str:
    return " ".join((text or "").replace("\xa0", " ").split()).lower()


def passage_is_gold_relevant(text: str, page_number: int | None, ev_spec: dict[str, Any]) -> bool:
    """Passage-level relevance check grounded strictly in frozen gold evidence annotations.

    Never counts a passage as relevant merely because it shares a company name or single number:
    requires matching an annotated gold/valid page AND every required distinctive evidence substring
    (or one complete distinctive pair when dual units exist in the filing).
    """
    if ev_spec["ground_truth_label"] == "INSUFFICIENT_EVIDENCE":
        return False
    valid_pages = set(ev_spec.get("gold_pages", [])) | set(ev_spec.get("also_valid_pages", []))
    if page_number not in valid_pages:
        return False
    nt = norm_ws(text)
    pairs = ev_spec.get("min_distinctive_pair") or []
    if pairs:
        return any(all(norm_ws(s) in nt for s in pair) for pair in pairs)
    subs = ev_spec.get("distinctive_match_substrings") or []
    if not subs:
        return False
    if ev_spec.get("require_all_substrings_in_single_passage", True):
        return all(norm_ws(s) in nt for s in subs)
    return any(norm_ws(s) in nt for s in subs)


class ExactTextCachedEmbeddingProvider:
    """In-memory exact-text cache for single-query embed() calls, leaving embed_batch() unchanged."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def embed(self, text: str) -> list[float]:
        cached = self._cache.get(text)
        if cached is not None:
            self.cache_hits += 1
            return list(cached)
        vec = self._inner.embed(text)
        self._cache[text] = list(vec)
        self.cache_misses += 1
        return list(vec)

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return self._inner.embed_batch(texts)


def _scroll_document_points(vs: Any, document_id: str) -> list[Any]:
    """Scroll all Qdrant points (with payload and vector) for a PDF document."""
    scroll_filter = vs._build_source_filter(source_type="pdf", source_id=document_id)
    points: list[Any] = []
    offset: Any = None
    while True:
        batch, offset = vs.client.scroll(
            collection_name=vs.collection_name,
            scroll_filter=scroll_filter,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=True,
        )
        points.extend(batch)
        if offset is None or not batch:
            break
    return points


def _find_non_empty_missing_pages(pdf_path: Path, expected_page_count: int, missing_pages: list[int]) -> list[int]:
    """Return missing page numbers that actually contain extractable text in the source PDF."""
    import pymupdf

    non_empty: list[int] = []
    doc = pymupdf.open(str(pdf_path))
    try:
        if len(doc) != expected_page_count:
            raise RuntimeError(
                f"PDF page count mismatch for {pdf_path.name}: actual={len(doc)} != manifest={expected_page_count}"
            )
        for pg in missing_pages:
            raw_text = (doc[pg - 1].get_text("text") or "").strip()
            if raw_text:
                non_empty.append(pg)
    finally:
        doc.close()
    return non_empty


def validate_collection_and_runtime_config(
    vs: Any,
    ret: Any,
    expected_dimensions: int,
    expected_embedding_model: str,
    expected_chunk_size: int,
    expected_chunk_overlap: int,
) -> None:
    """Validate Qdrant collection vector config and runtime embedding/chunking settings."""
    from qdrant_client import models

    if ret.embedding_provider.model != expected_embedding_model:
        raise RuntimeError(
            f"Embedding model mismatch: {ret.embedding_provider.model!r} != {expected_embedding_model!r}"
        )
    if ret.embedding_provider.expected_dimensions != expected_dimensions:
        raise RuntimeError(
            f"Embedding dimensions mismatch: {ret.embedding_provider.expected_dimensions} != {expected_dimensions}"
        )
    if ret.text_chunker.chunk_size != expected_chunk_size or ret.text_chunker.chunk_overlap != expected_chunk_overlap:
        raise RuntimeError(
            f"Chunker config mismatch: size={ret.text_chunker.chunk_size}, overlap={ret.text_chunker.chunk_overlap} "
            f"!= expected ({expected_chunk_size}, {expected_chunk_overlap})"
        )
    if vs.vector_size != expected_dimensions:
        raise RuntimeError(f"Vector store size mismatch: {vs.vector_size} != {expected_dimensions}")

    if vs.client.collection_exists(vs.collection_name):
        info = vs.client.get_collection(vs.collection_name)
        vec_cfg = info.config.params.vectors
        if vec_cfg.size != expected_dimensions:
            raise RuntimeError(
                f"Qdrant collection '{vs.collection_name}' vector size {vec_cfg.size} != {expected_dimensions}"
            )
        if vec_cfg.distance != models.Distance.COSINE:
            raise RuntimeError(
                f"Qdrant collection '{vs.collection_name}' distance {vec_cfg.distance} != Cosine"
            )


RECOVERABLE_INCOMPLETE_DOCS: dict[str, str] = {
    "DOC-CSCO-2026": "7566fa55-03ed-5133-b015-7e854a2efc1b",
}


def _is_recoverable_incomplete_doc(doc_key: str, doc_id: str) -> bool:
    """Return True only for the explicitly allowlisted Cisco document."""
    return RECOVERABLE_INCOMPLETE_DOCS.get(doc_key) == doc_id


def validate_existing_document_index(
    vs: Any,
    doc_spec: dict[str, Any],
    pdf_path: Path,
    expected_dimensions: int,
) -> dict[str, Any]:
    """Validate an existing Qdrant document index without running full PDF extraction.

    Returns a summary dict with `status` ('valid', 'missing', or 'incomplete' for
    allowlisted recovery) and counts.
    Raises RuntimeError if existing points fail any integrity check or if a
    non-recoverable document has an incomplete index.
    """
    doc_id = doc_spec["document_id"]
    doc_key = doc_spec["doc_key"]
    expected_page_count = doc_spec["page_count"]

    if not vs.client.collection_exists(vs.collection_name):
        return {"status": "missing", "chunks": 0, "pages": 0, "missing_pages": []}

    points = _scroll_document_points(vs, doc_id)
    if not points:
        return {"status": "missing", "chunks": 0, "pages": 0, "missing_pages": []}

    seen_ids: set[str] = set()
    chunk_indices: list[int] = []
    indexed_pages: set[int] = set()

    for pt in points:
        pl = pt.payload if isinstance(pt.payload, dict) else None
        if pl is None:
            raise RuntimeError(f"[{doc_key}] Point {pt.id} has missing/invalid payload.")

        if pl.get("source_type") != "pdf" or pl.get("source_id") != doc_id or pl.get("document_id") != doc_id:
            raise RuntimeError(
                f"[{doc_key}] Document identity mismatch on point {pt.id}: "
                f"source_type={pl.get('source_type')!r}, source_id={pl.get('source_id')!r}, "
                f"document_id={pl.get('document_id')!r}, expected={doc_id!r}"
            )

        text = pl.get("text")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"[{doc_key}] Point {pt.id} has empty or non-string text.")

        chunk_index = pl.get("chunk_index")
        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
            raise RuntimeError(f"[{doc_key}] Point {pt.id} has invalid chunk_index={chunk_index!r}.")

        page_number = pl.get("page_number")
        locator_type = pl.get("locator_type")
        locator = pl.get("locator")
        if (
            isinstance(page_number, bool)
            or not isinstance(page_number, int)
            or page_number < 1
            or page_number > expected_page_count
            or locator_type != "page"
            or not isinstance(locator, dict)
            or locator.get("page_number") != page_number
        ):
            raise RuntimeError(
                f"[{doc_key}] Point {pt.id} (chunk {chunk_index}) has invalid page metadata: "
                f"page_number={page_number!r}, locator_type={locator_type!r}, locator={locator!r}"
            )

        expected_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}:{page_number}:{chunk_index}"))
        actual_point_id = str(pt.id)
        if actual_point_id != expected_point_id:
            raise RuntimeError(
                f"[{doc_key}] Non-deterministic point ID on chunk {chunk_index}: "
                f"{actual_point_id} != {expected_point_id}"
            )
        if actual_point_id in seen_ids:
            raise RuntimeError(f"[{doc_key}] Duplicate point ID {actual_point_id}.")
        seen_ids.add(actual_point_id)

        vec = pt.vector
        if not isinstance(vec, (list, tuple)) or len(vec) != expected_dimensions:
            raise RuntimeError(
                f"[{doc_key}] Point {pt.id} vector dimension {len(vec) if isinstance(vec, (list, tuple)) else type(vec)} "
                f"!= {expected_dimensions}"
            )
        sq_norm = 0.0
        for val in vec:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise RuntimeError(f"[{doc_key}] Point {pt.id} vector contains non-finite value.")
            sq_norm += float(val) * float(val)
        if not math.isfinite(sq_norm) or sq_norm <= 0.0:
            raise RuntimeError(f"[{doc_key}] Point {pt.id} vector has zero or invalid norm.")

        chunk_indices.append(chunk_index)
        indexed_pages.add(page_number)

    if len(set(chunk_indices)) != len(chunk_indices):
        raise RuntimeError(
            f"[{doc_key}] Duplicate chunk indices detected: "
            f"count={len(points)}, unique={len(set(chunk_indices))}"
        )

    sorted_indices = sorted(chunk_indices)
    non_contiguous = sorted_indices != list(range(len(points)))

    missing_pages = sorted(set(range(1, expected_page_count + 1)) - indexed_pages)
    non_empty_missing: list[int] = []
    if missing_pages:
        non_empty_missing = _find_non_empty_missing_pages(pdf_path, expected_page_count, missing_pages)

    if non_contiguous or non_empty_missing:
        reasons: list[str] = []
        if non_contiguous:
            reasons.append(
                f"Non-contiguous chunk indices: count={len(points)}, "
                f"min={sorted_indices[0]}, max={sorted_indices[-1]}, unique={len(set(sorted_indices))}"
            )
        if non_empty_missing:
            reasons.append(
                f"Extraction gap detected: missing pages {non_empty_missing} contain extractable text."
            )
        detail = "; ".join(reasons)
        if _is_recoverable_incomplete_doc(doc_key, doc_id):
            return {
                "status": "incomplete",
                "chunks": len(points),
                "pages": len(indexed_pages),
                "missing_pages": missing_pages,
                "non_empty_missing_pages": non_empty_missing,
                "reason": detail,
            }
        raise RuntimeError(f"[{doc_key}] {detail}")

    return {
        "status": "valid",
        "chunks": len(points),
        "pages": len(indexed_pages),
        "missing_pages": missing_pages,
    }


def ensure_indexed(
    manifest: dict[str, Any],
    qdrant_dir: Path,
) -> dict[str, Any]:
    """Validate existing document indexes and index only missing documents into isolated Qdrant."""
    from app.core.config import settings
    from app.services.evidence_retrieval import EvidenceRetrievalService
    from app.services.pdf_extractor import extract_pdf_pages
    from app.services.vector_store import QdrantVectorStore

    index_meta_path = qdrant_dir / "real_v1_index_manifest.json"
    expected_docs = {d["document_id"]: d["sha256"] for d in manifest["documents"]}

    qdrant_dir.mkdir(parents=True, exist_ok=True)
    vs = QdrantVectorStore(path=qdrant_dir, collection_name=COLLECTION_NAME)
    ret = EvidenceRetrievalService(vector_store=vs)
    chunk_counts: dict[str, int] = {}
    page_counts: dict[str, int] = {}
    table_counts: dict[str, int | None] = {}
    reused_docs: list[str] = []
    indexed_docs: list[str] = []
    t_idx0 = time.perf_counter()

    try:
        validate_collection_and_runtime_config(
            vs=vs,
            ret=ret,
            expected_dimensions=settings.embedding_dimensions,
            expected_embedding_model=settings.ollama_embedding_model,
            expected_chunk_size=settings.chunk_size,
            expected_chunk_overlap=settings.chunk_overlap,
        )

        if index_meta_path.is_file():
            existing_meta = json.loads(index_meta_path.read_text(encoding="utf-8"))
            if existing_meta.get("indexed_doc_hashes") not in (None, expected_docs):
                raise RuntimeError("Existing real_v1_index_manifest.json document hashes do not match dataset manifest.")
            if existing_meta.get("embedding_model") not in (None, settings.ollama_embedding_model):
                raise RuntimeError(
                    f"Existing index manifest embedding_model={existing_meta.get('embedding_model')!r} "
                    f"!= {settings.ollama_embedding_model!r}"
                )
            if existing_meta.get("chunk_size") not in (None, settings.chunk_size) or existing_meta.get("chunk_overlap") not in (None, settings.chunk_overlap):
                raise RuntimeError("Existing index manifest chunking config does not match current settings.")

        # Phase 1: Validate all PDF hashes and all existing Qdrant document indexes BEFORE any extraction.
        doc_states: list[tuple[dict[str, Any], Path, dict[str, Any]]] = []
        for d in manifest["documents"]:
            pdf_path = DATASET_DIR / d["relative_path"]
            actual_sha = sha256_file(pdf_path)
            if actual_sha != d["sha256"]:
                raise RuntimeError(f"Hash mismatch on {pdf_path}: {actual_sha} != {d['sha256']}")

            validation = validate_existing_document_index(
                vs=vs,
                doc_spec=d,
                pdf_path=pdf_path,
                expected_dimensions=settings.embedding_dimensions,
            )
            doc_states.append((d, pdf_path, validation))
            if validation["status"] == "valid":
                missing_note = (
                    f", verified text-empty missing pages={validation['missing_pages']}"
                    if validation["missing_pages"]
                    else ""
                )
                print(
                    f"[index] Reusing validated {d['doc_key']}: "
                    f"chunks={validation['chunks']}, pages={validation['pages']}/{d['page_count']}{missing_note}",
                    flush=True,
                )
            elif validation["status"] == "incomplete":
                print(
                    f"[index] Incomplete index detected for {d['doc_key']} ({d['document_id']}): "
                    f"chunks={validation['chunks']}, pages={validation['pages']}/{d['page_count']} "
                    f"({validation.get('reason', 'incomplete')}); scheduling source-scoped recovery.",
                    flush=True,
                )
            else:
                print(f"[index] Pending indexing: {d['doc_key']} ({d['filename']})", flush=True)

        # Phase 2: Extract and index only documents that are not yet indexed or need recovery.
        for d, pdf_path, validation in doc_states:
            did = d["document_id"]
            if validation["status"] == "valid":
                reused_docs.append(d["doc_key"])
                chunk_counts[did] = validation["chunks"]
                page_counts[did] = d["page_count"]
                table_counts[did] = None
                continue

            if validation["status"] == "incomplete":
                if not _is_recoverable_incomplete_doc(d["doc_key"], did):
                    raise RuntimeError(
                        f"[{d['doc_key']}] Refusing incomplete-index recovery for non-recoverable document {did}."
                    )
                print(
                    f"[index] Clearing partial index for {d['doc_key']} ({did}) before re-indexing...",
                    flush=True,
                )
                vs.delete_document_chunks(did)

            print(f"[index] Extracting & indexing {d['doc_key']} ({d['filename']})...", flush=True)
            t_d0 = time.perf_counter()
            pages = extract_pdf_pages(pdf_path.read_bytes())
            expected_chunks = ret.text_chunker.chunk_pages(document_id=did, pages=pages)
            n_chunks = ret.index_chunks(
                source_type="pdf",
                source_id=did,
                chunks=expected_chunks,
            )
            dt_s = time.perf_counter() - t_d0
            n_tables = sum(len(p.tables) for p in pages)
            print(
                f"[index]   {d['doc_key']}: indexed pages={len(pages)}, "
                f"tables={n_tables}, chunks={n_chunks} ({dt_s:.1f}s)",
                flush=True,
            )
            indexed_docs.append(d["doc_key"])
            chunk_counts[did] = n_chunks
            page_counts[did] = len(pages)
            table_counts[did] = n_tables
    finally:
        vs.close()

    meta = {
        "dataset_id": manifest["dataset_id"],
        "dataset_sha256": manifest["hashes"]["dataset_sha256"],
        "collection_name": COLLECTION_NAME,
        "distance_metric": "Cosine",
        "embedding_model": settings.ollama_embedding_model,
        "embedding_dimensions": settings.embedding_dimensions,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "indexed_doc_hashes": expected_docs,
        "reused_docs": reused_docs,
        "newly_indexed_docs": indexed_docs,
        "page_counts": page_counts,
        "extracted_table_counts": table_counts,
        "chunk_counts": chunk_counts,
        "total_chunks": sum(chunk_counts.values()),
        "indexing_wall_seconds": round(time.perf_counter() - t_idx0, 2),
    }
    index_meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def compute_verdict_metrics(claim_rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(claim_rows)
    cm = {gt: {pr: 0 for pr in LABELS} for gt in LABELS}
    for r in claim_rows:
        cm[r["expected_verdict"]][r["actual_verdict"]] += 1

    correct = sum(cm[lbl][lbl] for lbl in LABELS)
    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    precs: list[float] = []
    recs: list[float] = []
    for lbl in LABELS:
        tp = cm[lbl][lbl]
        fp = sum(cm[other][lbl] for other in LABELS if other != lbl)
        fn = sum(cm[lbl][other] for other in LABELS if other != lbl)
        sup = sum(cm[lbl].values())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * rc / (p + rc)) if (p + rc) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(p, 4),
            "recall": round(rc, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": sup,
        }
        precs.append(p)
        recs.append(rc)
        f1s.append(f1)

    non_sup = sum(cm[gt][pr] for gt in LABELS if gt != "SUPPORTED" for pr in LABELS)
    false_sup = sum(cm[gt]["SUPPORTED"] for gt in LABELS if gt != "SUPPORTED")
    non_con = sum(cm[gt][pr] for gt in LABELS if gt != "CONTRADICTED" for pr in LABELS)
    false_con = sum(cm[gt]["CONTRADICTED"] for gt in LABELS if gt != "CONTRADICTED")
    insuf_total = sum(cm["INSUFFICIENT_EVIDENCE"].values())
    corr_insuf = cm["INSUFFICIENT_EVIDENCE"]["INSUFFICIENT_EVIDENCE"]

    return {
        "n_claims": n,
        "correct": correct,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_precision": round(sum(precs) / len(LABELS), 4),
        "macro_recall": round(sum(recs) / len(LABELS), 4),
        "macro_f1": round(sum(f1s) / len(LABELS), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "false_supported_count": false_sup,
        "non_supported_denominator": non_sup,
        "false_supported_rate": round(false_sup / non_sup, 4) if non_sup else 0.0,
        "false_contradicted_count": false_con,
        "non_contradicted_denominator": non_con,
        "false_contradicted_rate": round(false_con / non_con, 4) if non_con else 0.0,
        "correct_abstention_count": corr_insuf,
        "insufficient_evidence_denominator": insuf_total,
        "correct_abstention_rate": round(corr_insuf / insuf_total, 4) if insuf_total else 0.0,
    }


def compute_retrieval_and_relevance_metrics(claim_rows: list[dict[str, Any]]) -> dict[str, Any]:
    # Retrieval metrics apply to claims that have a ground-truth evidence passage (SUPPORTED + CONTRADICTED, n=24)
    verifiable = [r for r in claim_rows if r["expected_verdict"] != "INSUFFICIENT_EVIDENCE"]
    n_ver = len(verifiable)

    r1 = sum(1 for r in verifiable if r["retrieval_diag"]["gold_retrieved_rank_top10"] == 1)
    r3 = sum(
        1
        for r in verifiable
        if r["retrieval_diag"]["gold_retrieved_rank_top10"] is not None
        and r["retrieval_diag"]["gold_retrieved_rank_top10"] <= 3
    )
    r5 = sum(
        1
        for r in verifiable
        if r["retrieval_diag"]["gold_retrieved_rank_top5"] is not None
        and r["retrieval_diag"]["gold_retrieved_rank_top5"] <= 5
    )
    r10 = sum(
        1
        for r in verifiable
        if r["retrieval_diag"]["gold_retrieved_rank_top10"] is not None
        and r["retrieval_diag"]["gold_retrieved_rank_top10"] <= 10
    )
    mrr_top5 = (
        sum(
            1.0 / r["retrieval_diag"]["gold_retrieved_rank_top5"]
            for r in verifiable
            if r["retrieval_diag"]["gold_retrieved_rank_top5"] is not None
        )
        / n_ver
        if n_ver
        else 0.0
    )
    mrr_top10 = (
        sum(
            1.0 / r["retrieval_diag"]["gold_retrieved_rank_top10"]
            for r in verifiable
            if r["retrieval_diag"]["gold_retrieved_rank_top10"] is not None
        )
        / n_ver
        if n_ver
        else 0.0
    )
    prec_at_5 = (
        sum(r["retrieval_diag"]["gold_chunks_in_top5"] / 5.0 for r in verifiable) / n_ver
        if n_ver
        else 0.0
    )

    # Also dense-only & BM25-only reference Recall@5 across the document pool
    dense_r5 = sum(
        1
        for r in verifiable
        if r["retrieval_diag"]["dense_best_gold_rank"] is not None
        and r["retrieval_diag"]["dense_best_gold_rank"] <= 5
    )
    bm25_r5 = sum(
        1
        for r in verifiable
        if r["retrieval_diag"]["bm25_best_gold_rank"] is not None
        and r["retrieval_diag"]["bm25_best_gold_rank"] <= 5
    )

    # Relevance-stage window-level & claim-level metrics across ALL 32 claims
    tot_cand_win = sum(r["relevance_diag"]["candidate_windows"] for r in claim_rows)
    tot_kept_win = sum(r["relevance_diag"]["retained_windows"] for r in claim_rows)
    tot_gold_cand_win = sum(r["relevance_diag"]["gold_candidate_windows"] for r in claim_rows)
    tot_gold_kept_win = sum(r["relevance_diag"]["gold_retained_windows"] for r in claim_rows)
    tot_gold_rej_win = sum(r["relevance_diag"]["gold_rejected_windows"] for r in claim_rows)
    tot_irrel_cand_win = sum(r["relevance_diag"]["irrelevant_candidate_windows"] for r in claim_rows)
    tot_irrel_kept_win = sum(r["relevance_diag"]["irrelevant_retained_windows"] for r in claim_rows)

    claims_with_gold_retrieved = [
        r for r in verifiable if r["relevance_diag"]["gold_candidate_windows"] > 0
    ]
    claims_with_gold_retained = [
        r for r in verifiable if r["relevance_diag"]["gold_retained_windows"] > 0
    ]

    return {
        "retrieval_stage": {
            "verifiable_claims_denominator": n_ver,
            "recall_at_1_count": r1,
            "recall_at_1": round(r1 / n_ver, 4) if n_ver else 0.0,
            "recall_at_3_count": r3,
            "recall_at_3": round(r3 / n_ver, 4) if n_ver else 0.0,
            "recall_at_5_count": r5,
            "recall_at_5": round(r5 / n_ver, 4) if n_ver else 0.0,
            "recall_at_10_count": r10,
            "recall_at_10": round(r10 / n_ver, 4) if n_ver else 0.0,
            "mrr_at_5": round(mrr_top5, 4),
            "mrr_at_10": round(mrr_top10, 4),
            "precision_at_5": round(prec_at_5, 4),
            "dense_only_pool_recall_at_5_count": dense_r5,
            "dense_only_pool_recall_at_5": round(dense_r5 / n_ver, 4) if n_ver else 0.0,
            "bm25_only_pool_recall_at_5_count": bm25_r5,
            "bm25_only_pool_recall_at_5": round(bm25_r5 / n_ver, 4) if n_ver else 0.0,
            "all_documents_isolated": all(r["retrieval_diag"]["document_isolation_ok"] for r in claim_rows),
        },
        "relevance_stage": {
            "total_candidate_windows": tot_cand_win,
            "total_retained_windows": tot_kept_win,
            "overall_window_retention_rate": round(tot_kept_win / tot_cand_win, 4) if tot_cand_win else 0.0,
            "gold_candidate_windows": tot_gold_cand_win,
            "gold_retained_windows": tot_gold_kept_win,
            "gold_rejected_windows": tot_gold_rej_win,
            "relevant_evidence_retention_rate_window": (
                round(tot_gold_kept_win / tot_gold_cand_win, 4) if tot_gold_cand_win else 0.0
            ),
            "relevant_evidence_rejection_rate_window": (
                round(tot_gold_rej_win / tot_gold_cand_win, 4) if tot_gold_cand_win else 0.0
            ),
            "claims_with_gold_retrieved_top5": len(claims_with_gold_retrieved),
            "claims_with_gold_retained_for_nli": len(claims_with_gold_retained),
            "claim_level_conditional_gold_retention_rate": (
                round(len(claims_with_gold_retained) / len(claims_with_gold_retrieved), 4)
                if claims_with_gold_retrieved
                else 0.0
            ),
            "claim_level_end_to_end_gold_retention_rate": (
                round(len(claims_with_gold_retained) / n_ver, 4) if n_ver else 0.0
            ),
            "irrelevant_candidate_windows": tot_irrel_cand_win,
            "irrelevant_retained_windows": tot_irrel_kept_win,
            "irrelevant_evidence_acceptance_rate": (
                round(tot_irrel_kept_win / tot_irrel_cand_win, 4) if tot_irrel_cand_win else 0.0
            ),
            "kept_nli_irrelevant_window_share": (
                round(tot_irrel_kept_win / tot_kept_win, 4) if tot_kept_win else 0.0
            ),
        },
    }


def run_evaluation(
    run_label: str,
    model_key: str,
    overwrite: bool,
    *,
    enable_issuer_context: bool = False,
    enable_overlap_conflict_resolution: bool = False,
    experiment_config_path: str | None = None,
) -> None:
    from app.core.config import settings
    from app.schemas.verification import EvidenceItem, _compute_evidence_id
    from app.services.bm25 import BM25Index
    from app.services.claim_relevance import MIN_ANCHOR_COVERAGE, MIN_MATCHED_ANCHORS
    from app.services.embedding_provider import OllamaEmbeddingProvider
    from app.services.evidence_retrieval import EvidenceRetrievalService
    from app.services.nli_provider import CrossEncoderNLIProvider
    from app.services.vector_store import QdrantVectorStore
    from app.services.verification_pipeline import (
        VerificationPipelineService,
        resolve_policy_profile,
    )

    if run_label in PROTECTED_RUN_LABELS and overwrite:
        raise SystemExit(
            f"Refusing to overwrite protected benchmark artifact directory '{run_label}'."
        )

    out_dir = RESULTS_ROOT / run_label
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise SystemExit(
            f"Refusing to overwrite existing results directory {out_dir}. Pass --overwrite if intentional."
        )

    manifest, manifest_path, claims_path, ann_path, ev_path = load_and_verify_dataset(
        DATASET_DIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    index_meta = ensure_indexed(manifest, ISOLATED_QDRANT_DIR)

    annotations = [
        json.loads(line)
        for line in ann_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ev_specs = {
        row["claim_id"]: row
        for row in (
            json.loads(line)
            for line in ev_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    source_context_map = (
        build_issuer_context_map_from_manifest(manifest)
        if enable_issuer_context
        else None
    )

    spec = MODEL_SPECS[model_key]
    policy = resolve_policy_profile("experimental_m1_6")
    proc = psutil.Process(os.getpid())

    vs = QdrantVectorStore(path=ISOLATED_QDRANT_DIR, collection_name=COLLECTION_NAME)
    cached_embedder = ExactTextCachedEmbeddingProvider(OllamaEmbeddingProvider())
    ret = EvidenceRetrievalService(embedding_provider=cached_embedder, vector_store=vs)
    nli = CrossEncoderNLIProvider(
        model_id=spec["model_id"],
        model_revision=spec["model_revision"],
        onnx_filename=spec["onnx_filename"],
        expected_sha256=spec["expected_sha256"],
        expected_file_sha256=spec["expected_file_sha256"],
        expected_labels=spec["expected_labels"],
        enable_issuer_context=enable_issuer_context,
        source_context_map=source_context_map,
    )
    pipeline = VerificationPipelineService(
        retrieval_service=ret,
        nli_provider=nli,
        enable_overlap_conflict_resolution=enable_overlap_conflict_resolution,
        source_context_map=source_context_map,
    )
    assert pipeline._retrieval_service is ret
    assert pipeline._retrieval_service.embedding_provider is cached_embedder
    assert ret.embedding_provider is cached_embedder

    # Warm-up NLI provider
    _ = nli._ensure_loaded()
    warm_text = "The company earned $10 million in FY2025."
    warm_sid = "00000000-0000-0000-0000-000000000000"
    _ = nli.evaluate(
        "The company generated $10M in revenue in FY2025.",
        [
            EvidenceItem(
                evidence_id=_compute_evidence_id(
                    source_type="pdf",
                    source_id=warm_sid,
                    chunk_index=0,
                    text=warm_text,
                    locator_type=None,
                    locator=None,
                ),
                source_type="pdf",
                source_id=warm_sid,
                chunk_index=0,
                text=warm_text,
                retrieval_score=1.0,
            )
        ],
    )

    # Preload per-document full chunk pools and BM25 indexes for stage-1 retrieval diagnostics
    doc_pools: dict[str, list[Any]] = {}
    doc_bm25: dict[str, BM25Index] = {}
    doc_gold_chunks: dict[str, list[int]] = {}
    for d in manifest["documents"]:
        did = d["document_id"]
        pool = sorted(
            vs.list_source_passages(document_id=did, limit=5000),
            key=lambda p: p.chunk_index,
        )
        doc_pools[did] = pool
        doc_bm25[did] = BM25Index([p.text for p in pool])

    # Reset issuer context diagnostics after warm-up so only benchmark claims are recorded.
    nli.clear_issuer_context_events()
    all_issuer_context_events: list[Any] = []

    claim_rows: list[dict[str, Any]] = []
    t_eval0 = time.perf_counter()
    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    try:
        for idx, ann in enumerate(annotations, 1):
            cid = ann["claim_id"]
            did = ann["document_id"]
            ctext = ann["claim_text"]
            ev_spec = ev_specs[cid]
            pool = doc_pools[did]
            nli.clear_issuer_context_events()

            # Identify all chunks in the document pool that genuinely contain the gold evidence
            gold_chunk_set = {
                p.chunk_index
                for p in pool
                if passage_is_gold_relevant(p.text, p.page_number, ev_spec)
            }
            doc_gold_chunks[cid] = sorted(gold_chunk_set)

            # Full-pool Dense & BM25 rank diagnostics + actual retrieve(top_k=10) and pipeline verify_text
            t0 = time.perf_counter()
            resp = pipeline.verify_text(
                response_text=ctext,
                document_id=did,
                policy=policy,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            resp_dict = resp.model_dump(mode="json")
            claim_ctx_events = list(nli.issuer_context_events)
            all_issuer_context_events.extend(claim_ctx_events)

            # Also inspect retrieval rankings (top_k=5, top_k=10, full dense, full bm25)
            q_vec = ret.embedding_provider.embed(ctext)
            dense_full = vs.search(query_vector=q_vec, top_k=len(pool), document_id=did)
            dense_ranks = [p.chunk_index for p in dense_full]
            dense_best_gold_rank = next(
                (i + 1 for i, cidx in enumerate(dense_ranks) if cidx in gold_chunk_set),
                None,
            )

            bm25_full = doc_bm25[did].top_k(ctext, len(pool))
            bm25_ranks = [pool[i].chunk_index for i, _ in bm25_full]
            bm25_scores_top2 = [round(sc, 4) for _, sc in bm25_full[:2]]
            bm25_best_gold_rank = next(
                (i + 1 for i, cidx in enumerate(bm25_ranks) if cidx in gold_chunk_set),
                None,
            )

            ret_top5 = ret.retrieve(query=ctext, top_k=5, document_id=did)
            ret_top10 = ret.retrieve(query=ctext, top_k=10, document_id=did)
            top5_chunks = [p.chunk_index for p in ret_top5]
            top10_chunks = [p.chunk_index for p in ret_top10]

            gold_rank_top5 = next(
                (i + 1 for i, cidx in enumerate(top5_chunks) if cidx in gold_chunk_set),
                None,
            )
            gold_rank_top10 = next(
                (i + 1 for i, cidx in enumerate(top10_chunks) if cidx in gold_chunk_set),
                None,
            )

            doc_iso_ok = all(p.source_type == "pdf" and p.source_id == did for p in ret_top10)

            # Inspect windows across atomic claims
            cand_win = 0
            kept_win = 0
            gold_cand_win = 0
            gold_kept_win = 0
            gold_rej_win = 0
            irrel_cand_win = 0
            irrel_kept_win = 0
            kept_details = []
            rej_details = []

            for comp in resp_dict["claims"]:
                for ac in comp["atomic_claims"]:
                    for ev_item in ac["evidence_items"]:
                        pg = (ev_item.get("locator") or {}).get("page_number")
                        is_gold = passage_is_gold_relevant(ev_item["text"], pg, ev_spec)
                        cand_win += 1
                        kept_win += 1
                        if is_gold:
                            gold_cand_win += 1
                            gold_kept_win += 1
                        else:
                            irrel_cand_win += 1
                            irrel_kept_win += 1
                        if ev_item["source_id"] != did or ev_item["source_type"] != "pdf":
                            doc_iso_ok = False
                        kept_details.append(
                            {
                                "window_id": ev_item["window_id"],
                                "evidence_id": ev_item["evidence_id"],
                                "chunk_index": ev_item["chunk_index"],
                                "page_number": pg,
                                "is_gold_relevant": is_gold,
                                "coverage": (ev_item.get("relevance") or {}).get("coverage"),
                                "matched_terms": (ev_item.get("relevance") or {}).get("matched_terms"),
                                "missing_terms": (ev_item.get("relevance") or {}).get("missing_terms"),
                                "nli_label": ev_item["nli_label"],
                                "nli_scores": ev_item["nli_scores"],
                                "decisive": ev_item["decisive"],
                                "entailment_withheld_reason": ev_item.get("entailment_withheld_reason"),
                                "text": ev_item["text"],
                            }
                        )
                    for rej_item in ac["rejected_evidence"]:
                        pg = (rej_item.get("locator") or {}).get("page_number")
                        is_gold = passage_is_gold_relevant(rej_item["text"], pg, ev_spec)
                        cand_win += 1
                        if is_gold:
                            gold_cand_win += 1
                            gold_rej_win += 1
                        else:
                            irrel_cand_win += 1
                        if rej_item["source_id"] != did or rej_item["source_type"] != "pdf":
                            doc_iso_ok = False
                        rej_details.append(
                            {
                                "window_id": rej_item["window_id"],
                                "chunk_index": rej_item["chunk_index"],
                                "page_number": pg,
                                "is_gold_relevant": is_gold,
                                "reason_code": rej_item["reason_code"],
                                "coverage": rej_item["coverage"],
                                "matched_terms": rej_item["matched_terms"],
                                "missing_terms": rej_item["missing_terms"],
                                "text": rej_item["text"],
                            }
                        )

            actual_verdict = resp_dict["overall_verdict"]
            cur_rss = round(proc.memory_info().rss / (1024 * 1024), 2)
            if cur_rss > peak_rss_mb:
                peak_rss_mb = cur_rss

            row = {
                "claim_id": cid,
                "doc_key": ann["doc_key"],
                "document_id": did,
                "claim_types": ann["claim_types"],
                "claim_text": ctext,
                "expected_verdict": ann["ground_truth_label"],
                "actual_verdict": actual_verdict,
                "correct": actual_verdict == ann["ground_truth_label"],
                "gold_pages": ann["gold_pages"],
                "also_valid_pages": ann["also_valid_pages"],
                "wall_ms": wall_ms,
                "retrieval_diag": {
                    "doc_pool_size_chunks": len(pool),
                    "gold_chunk_indices_in_pool": sorted(gold_chunk_set),
                    "dense_best_gold_rank": dense_best_gold_rank,
                    "bm25_best_gold_rank": bm25_best_gold_rank,
                    "bm25_top2_scores": bm25_scores_top2,
                    "retrieved_top5_chunks": top5_chunks,
                    "retrieved_top5_pages": [p.page_number for p in ret_top5],
                    "gold_chunks_in_top5": sum(1 for c in top5_chunks if c in gold_chunk_set),
                    "gold_retrieved_rank_top5": gold_rank_top5,
                    "gold_retrieved_rank_top10": gold_rank_top10,
                    "table_context_preserved": any("[table:" in p.text.lower() for p in ret_top5),
                    "document_isolation_ok": doc_iso_ok,
                },
                "relevance_diag": {
                    "threshold": MIN_ANCHOR_COVERAGE,
                    "min_matched_anchors": MIN_MATCHED_ANCHORS,
                    "candidate_windows": cand_win,
                    "retained_windows": kept_win,
                    "gold_candidate_windows": gold_cand_win,
                    "gold_retained_windows": gold_kept_win,
                    "gold_rejected_windows": gold_rej_win,
                    "irrelevant_candidate_windows": irrel_cand_win,
                    "irrelevant_retained_windows": irrel_kept_win,
                    "retained_window_traces": kept_details,
                    "rejected_gold_window_traces": [w for w in rej_details if w["is_gold_relevant"]],
                    "top_rejected_window_traces": sorted(rej_details, key=lambda x: -x["coverage"])[:5],
                },
                "issuer_context_diag": (
                    _summarize_issuer_context_events(claim_ctx_events)
                    if enable_issuer_context
                    else None
                ),
                "response": resp_dict,
            }
            claim_rows.append(row)
            print(
                f"[{run_label}:{model_key}] {idx:02d}/{len(annotations)} {cid:10s} | "
                f"exp={ann['ground_truth_label']:21s} act={actual_verdict:21s} | "
                f"dense_gold={str(dense_best_gold_rank):4s} bm25_gold={str(bm25_best_gold_rank):4s} "
                f"ret5_gold={str(gold_rank_top5):4s} | gold_win={gold_kept_win}/{gold_cand_win} "
                f"kept={kept_win}/{cand_win} ({wall_ms:.0f}ms)",
                flush=True,
            )
    finally:
        vs.close()

    total_eval_s = round(time.perf_counter() - t_eval0, 2)
    stage_metrics = compute_retrieval_and_relevance_metrics(claim_rows)
    verdict_metrics = compute_verdict_metrics(claim_rows)

    config_snapshot = {
        "run_label": run_label,
        "dataset_id": manifest["dataset_id"],
        "dataset_sha256": manifest["hashes"]["dataset_sha256"],
        "manifest_sha256": sha256_file(manifest_path),
        "claims_sha256": manifest["hashes"]["claims_v1_jsonl_sha256"],
        "annotations_sha256": manifest["hashes"]["annotations_v1_jsonl_sha256"],
        "evidence_sha256": manifest["hashes"]["gold_evidence_passages_v1_jsonl_sha256"],
        "git_sha": git_sha(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "isolated_qdrant_dir": str(ISOLATED_QDRANT_DIR),
        "qdrant_collection": COLLECTION_NAME,
        "index_manifest": index_meta,
        "nli_model": spec,
        "policy_profile": "experimental_m1_6",
        "policy_thresholds": {
            "min_decisive_probability": policy.min_decisive_probability,
            "min_entailment_probability": policy.effective_entailment_threshold,
            "min_contradiction_probability": policy.effective_contradiction_threshold,
            "min_conflict_probability": policy.min_conflict_probability,
            "min_supporting_sources": policy.min_supporting_sources,
        },
        "retrieval_settings": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "retrieval_top_k": settings.retrieval_top_k,
            "hybrid_search_enabled": settings.hybrid_search_enabled,
            "hybrid_rrf_k": settings.hybrid_rrf_k,
            "hybrid_candidate_limit": settings.hybrid_candidate_limit,
            "ollama_embedding_model": settings.ollama_embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
        },
        "relevance_settings": {
            "min_anchor_coverage": MIN_ANCHOR_COVERAGE,
            "min_matched_anchors": MIN_MATCHED_ANCHORS,
        },
        "issuer_context": {
            "enabled": enable_issuer_context,
            "experiment_config_path": experiment_config_path,
            "source_count": len(source_context_map) if source_context_map is not None else 0,
            "summary": (
                _summarize_issuer_context_events(all_issuer_context_events)
                if enable_issuer_context
                else None
            ),
        },
        "overlap_conflict_resolution": {
            "enabled": enable_overlap_conflict_resolution,
        },
        "runtime": {
            "total_eval_seconds": total_eval_s,
            "mean_claim_wall_ms": round(sum(r["wall_ms"] for r in claim_rows) / len(claim_rows), 2),
            "peak_rss_mb": peak_rss_mb,
        },
    }

    (out_dir / "config_and_hashes.json").write_text(
        json.dumps(config_snapshot, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "retrieval_and_relevance_metrics.json").write_text(
        json.dumps(stage_metrics, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "verification_metrics.json").write_text(
        json.dumps(verdict_metrics, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "confusion_matrix.json").write_text(
        json.dumps(verdict_metrics["confusion_matrix"], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "predictions_full.json").write_text(
        json.dumps(
            {
                "config": config_snapshot,
                "retrieval_and_relevance_metrics": stage_metrics,
                "verification_metrics": verdict_metrics,
                "claims": claim_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\n=== STAGE METRICS SUMMARY ===")
    print(json.dumps(stage_metrics, indent=2))
    print("\n=== VERIFICATION METRICS SUMMARY ===")
    print(json.dumps(verdict_metrics, indent=2))
    print(f"\nSaved all {run_label} artifacts to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-config",
        default=None,
        help="Optional JSON experiment config path (e.g. benchmarks/config/e1a_issuer_context_v1.json).",
    )
    parser.add_argument(
        "--run-label",
        default=None,
        help="Subdirectory under vm_p1_relevance_real_v1 (e.g. e1a_issuer_context_v1).",
    )
    parser.add_argument("--nli-model", choices=tuple(MODEL_SPECS.keys()), default=None)
    parser.add_argument(
        "--enable-issuer-context",
        action="store_true",
        default=False,
        help="Enable optional trusted issuer context at the NLI premise boundary (disabled by default).",
    )
    parser.add_argument(
        "--enable-overlap-conflict-resolution",
        action="store_true",
        default=False,
        help="Enable E1-B same-chunk overlap-group conflict resolution (disabled by default).",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    exp_cfg: dict[str, Any] = {}
    if args.experiment_config:
        cfg_path = Path(args.experiment_config)
        exp_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    run_label = args.run_label or exp_cfg.get("run_label")
    if not run_label:
        parser.error("--run-label is required (or specify run_label in --experiment-config).")
    model_key = args.nli_model or exp_cfg.get("nli_model") or "deberta_fp32"
    enable_issuer_context = bool(
        args.enable_issuer_context or exp_cfg.get("enable_issuer_context", False)
    )
    enable_overlap_conflict_resolution = bool(
        args.enable_overlap_conflict_resolution
        or exp_cfg.get("enable_overlap_conflict_resolution", False)
    )

    run_evaluation(
        run_label,
        model_key,
        args.overwrite,
        enable_issuer_context=enable_issuer_context,
        enable_overlap_conflict_resolution=enable_overlap_conflict_resolution,
        experiment_config_path=args.experiment_config,
    )


if __name__ == "__main__":
    main()
