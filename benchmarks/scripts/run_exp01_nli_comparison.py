"""Experiment 01: Controlled comparison of MiniLM vs DeBERTa-v3-base FP32 NLI.

Uses frozen evidence passages from `vdf005_compound_predictions.json`.
Zero production code modified. No retrieval re-run. No INT8.

Runs each model in an isolated subprocess for clean RAM/RSS measurement,
then aggregates results into:
- EXP01_NLI_PREDICTIONS.csv
- EXP01_CONFUSION_MATRICES.json

Usage:
    backend\\.venv\\Scripts\\python.exe benchmarks/scripts/run_exp01_nli_comparison.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psutil

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend"))

TRACE_PATH = (
    REPO_ROOT
    / "benchmarks/results/v1_experiments/vdf005_compound/vdf005_compound_predictions.json"
)
HUB_DIR = Path.home() / ".cache" / "huggingface" / "hub"

MODELS: dict[str, dict[str, str]] = {
    "minilm": {
        "short_name": "minilm_l6_fp32",
        "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
        "repo_dir": "models--cross-encoder--nli-MiniLM2-L6-H768",
        "onnx_rel": "onnx/model.onnx",
    },
    "deberta_fp32": {
        "short_name": "deberta_v3_base_mfa_fp32",
        "model_id": "Xenova/DeBERTa-v3-base-mnli-fever-anli",
        "repo_dir": "models--Xenova--DeBERTa-v3-base-mnli-fever-anli",
        "onnx_rel": "onnx/model.onnx",
    },
}

VERDICT_LABELS = ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")
NLI_LABELS = ("entailment", "contradiction", "neutral")
MAX_LENGTH = 512
BATCH_SIZE = 8
NUM_THREADS = 4


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_snapshot(repo_dir: str) -> Path:
    snaps = sorted((HUB_DIR / repo_dir / "snapshots").iterdir())
    if not snaps:
        raise FileNotFoundError(f"No cached snapshot for {repo_dir}")
    return snaps[0]


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64, copy=False)
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _extract_frozen_claims(trace: dict[str, Any]) -> list[dict[str, Any]]:
    claims = []
    for r in trace["results"]:
        resp = r["response"]
        comp_list = []
        for comp in resp["claims"]:
            atom_list = []
            for atom in comp["atomic_claims"]:
                evs = []
                for ev in atom.get("evidence_items", []):
                    loc = ev.get("locator") or {}
                    evs.append(
                        {
                            "window_id": ev["window_id"],
                            "evidence_id": ev["evidence_id"],
                            "parent_evidence_id": ev["parent_evidence_id"],
                            "source_type": ev["source_type"],
                            "source_id": ev["source_id"],
                            "chunk_index": ev["chunk_index"],
                            "sentence_indices": ev["sentence_indices"],
                            "page_number": loc.get("page_number"),
                            "text": ev["text"],
                            "retrieval_score": ev.get("retrieval_score"),
                            "saved_nli_label": ev.get("nli_label"),
                            "saved_nli_scores": ev.get("nli_scores"),
                            "saved_decisive": ev.get("decisive"),
                        }
                    )
                atom_list.append(
                    {
                        "claim_index": atom["claim_index"],
                        "claim_text": atom["claim_text"],
                        "saved_verdict": atom["verdict"],
                        "saved_reason_code": atom["reason_code"],
                        "rejected_count": len(atom.get("rejected_evidence", [])),
                        "candidate_count": atom.get("candidate_window_count"),
                        "deterministic_finding": atom.get("deterministic_finding"),
                        "evidence_items": evs,
                    }
                )
            comp_list.append(
                {
                    "original_claim_text": comp["original_claim_text"],
                    "is_decomposed": comp["is_decomposed"],
                    "decomposition_limitation": comp.get("decomposition_limitation"),
                    "atomic_claims": atom_list,
                }
            )
        claims.append(
            {
                "id": r["id"],
                "doc_key": r["doc_key"],
                "document_id": r["document_id"],
                "category": r["category"],
                "expected_verdict": r["expected_verdict"],
                "expected_page": r.get("expected_page"),
                "claim": r["claim"],
                "source_passage": r.get("source_passage"),
                "saved_actual_verdict": r["actual_verdict"],
                "saved_correct": r["correct"],
                "saved_nli_ms": resp.get("stage_latency_ms", {}).get("nli_ms", 0.0),
                "claims": comp_list,
            }
        )
    return claims


def run_worker(model_key: str, out_json: Path) -> None:
    """Isolated worker subprocess for a single model."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    spec = MODELS[model_key]
    snap = _find_snapshot(spec["repo_dir"])
    onnx_path = snap / spec["onnx_rel"]
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    id2label = {int(k): v.strip().lower() for k, v in cfg["id2label"].items()}
    pad_token_id = int(cfg.get("pad_token_id", 0))
    max_pos = int(cfg.get("max_position_embeddings", 512))
    model_type = str(cfg.get("model_type", "")).strip().lower()
    if model_type in {"roberta", "xlm-roberta"}:
        arch_limit = max_pos - (pad_token_id + 1)
    else:
        arch_limit = max_pos
    effective_max_length = min(MAX_LENGTH, arch_limit)

    tok_cfg_path = snap / "tokenizer_config.json"
    has_tokenizer_config = tok_cfg_path.is_file()
    tok_max_len = None
    if has_tokenizer_config:
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        tok_max_len = tok_cfg.get("model_max_length")
        if isinstance(tok_max_len, int) and 0 < tok_max_len < 1_000_000:
            effective_max_length = min(effective_max_length, tok_max_len)

    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    frozen_claims = _extract_frozen_claims(trace)

    # Measure memory & load model
    proc = psutil.Process(os.getpid())
    rss_before_load = proc.memory_info().rss / (1024 * 1024)

    t_load0 = time.perf_counter()
    tokenizer_raw = Tokenizer.from_file(str(snap / "tokenizer.json"))
    tokenizer_raw.no_truncation()
    tokenizer_raw.no_padding()

    tokenizer_trunc = Tokenizer.from_file(str(snap / "tokenizer.json"))
    tokenizer_trunc.enable_truncation(max_length=effective_max_length)
    tokenizer_trunc.no_padding()

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = NUM_THREADS
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    rss_after_load = proc.memory_info().rss / (1024 * 1024)

    input_names = {i.name for i in session.get_inputs()}
    accepts_tt = "token_type_ids" in input_names
    out_name = session.get_outputs()[0].name

    def infer_batch(pairs: list[tuple[str, str]]) -> tuple[np.ndarray, list[int], list[int], list[bool]]:
        raw_lens = []
        eff_lens = []
        trunc_flags = []
        encs = []
        for prem, hyp in pairs:
            raw_enc = tokenizer_raw.encode(prem, hyp)
            rl = len(raw_enc.ids)
            raw_lens.append(rl)
            if rl > effective_max_length:
                enc = tokenizer_trunc.encode(prem, hyp)
                trunc_flags.append(True)
            else:
                enc = raw_enc
                trunc_flags.append(False)
            eff_lens.append(len(enc.ids))
            encs.append(enc)

        max_seq = max(len(e.ids) for e in encs)
        ids = np.full((len(encs), max_seq), pad_token_id, dtype=np.int64)
        mask = np.zeros((len(encs), max_seq), dtype=np.int64)
        tt = np.zeros((len(encs), max_seq), dtype=np.int64) if accepts_tt else None
        for idx, enc in enumerate(encs):
            L = len(enc.ids)
            ids[idx, :L] = enc.ids
            mask[idx, :L] = enc.attention_mask
            if tt is not None and getattr(enc, "type_ids", None) is not None:
                tt[idx, :L] = enc.type_ids

        feeds = {"input_ids": ids, "attention_mask": mask}
        if tt is not None:
            feeds["token_type_ids"] = tt
        logits = session.run([out_name], feeds)[0]
        probs = _softmax_f64(logits)
        return probs, raw_lens, eff_lens, trunc_flags

    # Warm-up (excluded from latency metrics)
    _ = infer_batch([("The company earned $10M in 2025.", "The company made $10 million in 2025.")])

    pair_records: list[dict[str, Any]] = []
    failed_inferences = 0
    total_nli_ms = 0.0
    atomic_latencies: list[float] = []
    pair_latencies_single: list[float] = []

    peak_rss = rss_after_load

    for c in frozen_claims:
        for comp in c["claims"]:
            for atom in comp["atomic_claims"]:
                evs = atom["evidence_items"]
                if not evs:
                    continue
                pairs = [(ev["text"], atom["claim_text"]) for ev in evs]
                t0 = time.perf_counter()
                try:
                    batch_probs_list = []
                    raw_lens_all = []
                    eff_lens_all = []
                    trunc_all = []
                    for start in range(0, len(pairs), BATCH_SIZE):
                        sub = pairs[start : start + BATCH_SIZE]
                        bp, rl, el, tf = infer_batch(sub)
                        batch_probs_list.append(bp)
                        raw_lens_all.extend(rl)
                        eff_lens_all.extend(el)
                        trunc_all.extend(tf)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    total_nli_ms += dt_ms
                    atomic_latencies.append(dt_ms)
                    probs = np.vstack(batch_probs_list)
                    per_pair_ms = dt_ms / len(pairs)
                    for i, ev in enumerate(evs):
                        mapped = {id2label[k]: float(probs[i, k]) for k in range(3)}
                        pred_lbl = max(NLI_LABELS, key=lambda l: mapped[l])
                        pair_records.append(
                            {
                                "claim_id": c["id"],
                                "atomic_index": atom["claim_index"],
                                "window_id": ev["window_id"],
                                "evidence_id": ev["evidence_id"],
                                "page_number": ev["page_number"],
                                "status": "ok",
                                "error": None,
                                "predicted_label": pred_lbl,
                                "p_entailment": mapped["entailment"],
                                "p_contradiction": mapped["contradiction"],
                                "p_neutral": mapped["neutral"],
                                "raw_token_len": raw_lens_all[i],
                                "effective_token_len": eff_lens_all[i],
                                "truncated": trunc_all[i],
                                "latency_ms": round(per_pair_ms, 3),
                                "atomic_batch_latency_ms": round(dt_ms, 3),
                                "atomic_batch_size": len(pairs),
                            }
                        )
                        pair_latencies_single.append(per_pair_ms)
                except Exception as exc:
                    failed_inferences += len(pairs)
                    for ev in evs:
                        pair_records.append(
                            {
                                "claim_id": c["id"],
                                "atomic_index": atom["claim_index"],
                                "window_id": ev["window_id"],
                                "evidence_id": ev["evidence_id"],
                                "page_number": ev["page_number"],
                                "status": "error",
                                "error": str(exc),
                                "predicted_label": None,
                                "p_entailment": None,
                                "p_contradiction": None,
                                "p_neutral": None,
                                "raw_token_len": None,
                                "effective_token_len": None,
                                "truncated": None,
                                "latency_ms": None,
                                "atomic_batch_latency_ms": None,
                                "atomic_batch_size": len(pairs),
                            }
                        )
                cur_rss = proc.memory_info().rss / (1024 * 1024)
                if cur_rss > peak_rss:
                    peak_rss = cur_rss

    rss_after_run = proc.memory_info().rss / (1024 * 1024)
    if rss_after_run > peak_rss:
        peak_rss = rss_after_run

    # Also measure single-pair (batch=1) latency across all 65 pairs (separate quick pass for unbatched profile)
    unbatched_lats = []
    for c in frozen_claims:
        for comp in c["claims"]:
            for atom in comp["atomic_claims"]:
                for ev in atom["evidence_items"]:
                    t0 = time.perf_counter()
                    _ = infer_batch([(ev["text"], atom["claim_text"])])
                    unbatched_lats.append((time.perf_counter() - t0) * 1000.0)

    rss_final = proc.memory_info().rss / (1024 * 1024)
    peak_rss = max(peak_rss, rss_final)

    payload = {
        "model_key": model_key,
        "short_name": spec["short_name"],
        "model_id": spec["model_id"],
        "revision": snap.name,
        "onnx_rel": spec["onnx_rel"],
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "onnx_sha256": _sha256_file(onnx_path),
        "model_type": model_type,
        "id2label": {str(k): v for k, v in id2label.items()},
        "pad_token_id": pad_token_id,
        "max_position_embeddings": max_pos,
        "has_tokenizer_config": has_tokenizer_config,
        "tokenizer_config_model_max_length": tok_max_len,
        "effective_max_length": effective_max_length,
        "accepts_token_type_ids": accepts_tt,
        "batch_size": BATCH_SIZE,
        "num_threads": NUM_THREADS,
        "load_ms": round(load_ms, 2),
        "memory_mb": {
            "rss_before_load": round(rss_before_load, 2),
            "rss_after_load": round(rss_after_load, 2),
            "rss_after_run": round(rss_after_run, 2),
            "delta_load": round(rss_after_load - rss_before_load, 2),
            "delta_total": round(rss_after_run - rss_before_load, 2),
            "peak_rss_sampled": round(peak_rss, 2),
        },
        "latency_ms": {
            "total_nli_ms": round(total_nli_ms, 2),
            "pair_batch_mean_ms": round(float(np.mean(pair_latencies_single)), 2),
            "pair_batch_p50_ms": round(float(np.median(pair_latencies_single)), 2),
            "pair_batch_p95_ms": round(float(np.percentile(pair_latencies_single, 95)), 2),
            "atomic_call_mean_ms": round(float(np.mean(atomic_latencies)), 2),
            "atomic_call_p50_ms": round(float(np.median(atomic_latencies)), 2),
            "atomic_call_p95_ms": round(float(np.percentile(atomic_latencies, 95)), 2),
            "pair_unbatched_mean_ms": round(float(np.mean(unbatched_lats)), 2),
            "pair_unbatched_p50_ms": round(float(np.median(unbatched_lats)), 2),
            "pair_unbatched_p95_ms": round(float(np.percentile(unbatched_lats, 95)), 2),
        },
        "failed_inferences": failed_inferences,
        "truncated_count": sum(1 for r in pair_records if r["truncated"]),
        "total_pairs": len(pair_records),
        "pairs": pair_records,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _compute_verdict_metrics(
    y_true: list[str], y_pred: list[str]
) -> dict[str, Any]:
    labels = list(VERDICT_LABELS)
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[idx[t], idx[p]] += 1

    per_class = {}
    f1s = []
    weights = []
    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        sup = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": sup,
            "predicted_count": int(cm[:, i].sum()),
        }
        f1s.append(f1)
        weights.append(sup)

    n = len(y_true)
    correct = int(np.trace(cm))
    acc = correct / n if n else 0.0
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.average(f1s, weights=weights)) if sum(weights) else 0.0

    # FSR: predicted SUPPORTED among non-SUPPORTED claims (CONTRADICTED + INSUFFICIENT_EVIDENCE)
    non_sup = int(cm[1, :].sum() + cm[2, :].sum())
    fp_sup = int(cm[1, 0] + cm[2, 0])
    fsr = fp_sup / non_sup if non_sup else 0.0

    # FCR: predicted CONTRADICTED among non-CONTRADICTED claims (SUPPORTED + INSUFFICIENT_EVIDENCE)
    non_con = int(cm[0, :].sum() + cm[2, :].sum())
    fp_con = int(cm[0, 1] + cm[2, 1])
    fcr = fp_con / non_con if non_con else 0.0

    # Correct abstention: predicted INSUFFICIENT_EVIDENCE among INSUFFICIENT_EVIDENCE
    insuf_total = int(cm[2, :].sum())
    correct_abst = int(cm[2, 2]) / insuf_total if insuf_total else 0.0

    insuf_pred = int(cm[:, 2].sum())

    return {
        "n": n,
        "correct": correct,
        "incorrect": n - correct,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "false_supported_count": fp_sup,
        "false_supported_denom": non_sup,
        "false_supported_rate": round(fsr, 4),
        "false_contradicted_count": fp_con,
        "false_contradicted_denom": non_con,
        "false_contradicted_rate": round(fcr, 4),
        "correct_abstention_count": int(cm[2, 2]),
        "correct_abstention_denom": insuf_total,
        "correct_abstention_rate": round(correct_abst, 4),
        "insufficient_pred_count": insuf_pred,
        "insufficient_pred_rate": round(insuf_pred / n, 4) if n else 0.0,
        "per_class": per_class,
        "confusion_matrix_labels": labels,
        "confusion_matrix": cm.tolist(),
    }


def _replay_verdicts(
    frozen_claims: list[dict[str, Any]],
    worker_data: dict[str, Any],
    *,
    policy_name: str = "experimental_m1_6",
    use_arithmetic: bool = True,
) -> list[dict[str, Any]]:
    """Replay VeriDoc's exact verdict aggregation & guards on frozen evidence."""
    from app.schemas.verification import NLILabel, NLIResult, NLIScores, Verdict
    from app.services.claim_reasoning import entailment_guard, evaluate_arithmetic_claim
    from app.services.verdict_aggregation import (
        ReasonCode,
        WindowNLIObservation,
        aggregate_claim_verdict,
        experimental_m16_aggregation_policy,
        legacy_aggregation_policy,
    )
    from app.services.verification_pipeline import _combine_with_arithmetic, _rollup_verdict

    policy = (
        experimental_m16_aggregation_policy()
        if policy_name == "experimental_m1_6"
        else legacy_aggregation_policy()
    )

    pair_lookup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for p in worker_data["pairs"]:
        pair_lookup[(p["claim_id"], p["atomic_index"], p["window_id"])] = p

    out = []
    for c in frozen_claims:
        comp_verdicts = []
        atomic_details = []
        for comp in c["claims"]:
            atom_verdicts = []
            for atom in comp["atomic_claims"]:
                obs_list = []
                for ev in atom["evidence_items"]:
                    rec = pair_lookup[(c["id"], atom["claim_index"], ev["window_id"])]
                    if rec["status"] != "ok":
                        continue
                    pe, pc, pn = rec["p_entailment"], rec["p_contradiction"], rec["p_neutral"]
                    total_p = pe + pc + pn
                    if abs(total_p - 1.0) > 1e-9:
                        pe, pc, pn = pe / total_p, pc / total_p, pn / total_p
                    scores = NLIScores(
                        entailment=pe,
                        contradiction=pc,
                        neutral=pn,
                    )
                    nli_res = NLIResult(
                        evidence_id=ev["evidence_id"],
                        scores=scores,
                        predicted_label=scores.predicted_label(),
                        model_id=worker_data["model_id"],
                        model_revision=worker_data["revision"],
                    )
                    obs_list.append(
                        WindowNLIObservation(
                            window_id=ev["window_id"],
                            parent_evidence_id=ev["parent_evidence_id"],
                            source_type=ev["source_type"],
                            source_id=ev["source_id"],
                            chunk_index=ev["chunk_index"],
                            sentence_indices=tuple(ev["sentence_indices"]),
                            text=ev["text"],
                            nli_result=nli_res,
                        )
                    )
                untrusted = {}
                for obs in obs_list:
                    if obs.nli_result.predicted_label is NLILabel.ENTAILMENT:
                        guard = entailment_guard(atom["claim_text"], obs.text)
                        if not guard.trusted and guard.reason_code:
                            untrusted[obs.window_id] = guard.reason_code

                outcome = aggregate_claim_verdict(
                    claim_text=atom["claim_text"],
                    observations=obs_list,
                    policy=policy,
                    untrusted_entailment_windows=untrusted,
                )
                if not obs_list and atom["rejected_count"] > 0:
                    import dataclasses

                    outcome = dataclasses.replace(
                        outcome,
                        reason_code=ReasonCode.NO_RELEVANT_EVIDENCE,
                        reason="All retrieved windows were rejected as not relevant.",
                    )

                finding_effect = ""
                if use_arithmetic and atom["evidence_items"]:
                    finding = evaluate_arithmetic_claim(
                        atom["claim_text"],
                        [(ev["window_id"], ev["text"]) for ev in atom["evidence_items"]],
                    )
                    if finding is not None:
                        outcome, finding_effect = _combine_with_arithmetic(
                            outcome,
                            finding,
                            observations=obs_list,
                            policy=policy,
                        )

                atom_verdicts.append(outcome.verdict)
                atomic_details.append(
                    {
                        "claim_index": atom["claim_index"],
                        "verdict": outcome.verdict.value,
                        "reason_code": outcome.reason_code.value,
                        "has_conflict": outcome.has_conflict,
                        "untrusted_entailments": untrusted,
                        "arithmetic_effect": finding_effect,
                    }
                )
            cv, _ = _rollup_verdict(
                atom_verdicts,
                decomposition_limitation=comp.get("decomposition_limitation"),
            )
            comp_verdicts.append(cv)
        overall_v, _ = _rollup_verdict(comp_verdicts)
        out.append(
            {
                "id": c["id"],
                "expected_verdict": c["expected_verdict"],
                "predicted_verdict": overall_v.value,
                "correct": overall_v.value == c["expected_verdict"],
                "reason_codes": "; ".join(a["reason_code"] for a in atomic_details),
                "has_conflict": any(a["has_conflict"] for a in atomic_details),
                "untrusted_entailments": {
                    k: v
                    for a in atomic_details
                    for k, v in a["untrusted_entailments"].items()
                },
                "atomic_details": atomic_details,
            }
        )
    return out


def orchestrate(reuse_workers: bool = False) -> None:
    scratch_dir = REPO_ROOT / "benchmarks/scratch/exp01"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable

    worker_outputs: dict[str, dict[str, Any]] = {}
    for model_key in ("minilm", "deberta_fp32"):
        out_json = scratch_dir / f"{model_key}_worker.json"
        if reuse_workers and out_json.is_file():
            print(f"=== Reusing cached worker output for {model_key} ===")
        else:
            print(f"=== Running isolated worker for {model_key} ===")
            subprocess.run(
                [py_exe, str(Path(__file__).resolve()), "--worker", model_key, "--out", str(out_json)],
                check=True,
            )
        data = json.loads(out_json.read_text(encoding="utf-8"))
        worker_outputs[model_key] = data
        print(
            f"  Loaded in {data['load_ms']}ms | Size={data['onnx_size_mb']}MB | "
            f"Total NLI={data['latency_ms']['total_nli_ms']}ms | "
            f"Peak RSS={data['memory_mb']['peak_rss_sampled']}MB | "
            f"Truncated={data['truncated_count']}/{data['total_pairs']} | "
            f"Failed={data['failed_inferences']}"
        )

    trace = json.loads(TRACE_PATH.read_text(encoding="utf-8"))
    frozen_claims = _extract_frozen_claims(trace)

    # Check MiniLM parity against saved vdf005_compound_predictions.json
    minilm_lookup = {
        (p["claim_id"], p["atomic_index"], p["window_id"]): p
        for p in worker_outputs["minilm"]["pairs"]
    }
    deberta_lookup = {
        (p["claim_id"], p["atomic_index"], p["window_id"]): p
        for p in worker_outputs["deberta_fp32"]["pairs"]
    }
    max_prob_diff = 0.0
    label_mismatches = 0
    for c in frozen_claims:
        for comp in c["claims"]:
            for atom in comp["atomic_claims"]:
                for ev in atom["evidence_items"]:
                    m = minilm_lookup[(c["id"], atom["claim_index"], ev["window_id"])]
                    saved = ev["saved_nli_scores"]
                    diff = max(
                        abs(m["p_entailment"] - saved["entailment"]),
                        abs(m["p_contradiction"] - saved["contradiction"]),
                        abs(m["p_neutral"] - saved["neutral"]),
                    )
                    if diff > max_prob_diff:
                        max_prob_diff = diff
                    if m["predicted_label"] != ev["saved_nli_label"]:
                        label_mismatches += 1
    print(f"\nMiniLM parity vs saved vdf005 trace: max_prob_diff={max_prob_diff:.6f}, label_mismatches={label_mismatches}")

    # Replay verdicts under experimental_m1_6 (with & without arithmetic) and legacy (0.50)
    replays: dict[str, dict[str, list[dict[str, Any]]]] = {}
    metrics_summary: dict[str, dict[str, Any]] = {}
    for mk in ("minilm", "deberta_fp32"):
        replays[mk] = {}
        metrics_summary[mk] = {}
        for mode_name, pol, use_arith in (
            ("exp_m1_6_with_arith", "experimental_m1_6", True),
            ("exp_m1_6_no_arith", "experimental_m1_6", False),
            ("legacy_050_no_arith", "legacy", False),
        ):
            r = _replay_verdicts(frozen_claims, worker_outputs[mk], policy_name=pol, use_arithmetic=use_arith)
            replays[mk][mode_name] = r
            y_t = [x["expected_verdict"] for x in r]
            y_p = [x["predicted_verdict"] for x in r]
            metrics_summary[mk][mode_name] = _compute_verdict_metrics(y_t, y_p)
            ms = metrics_summary[mk][mode_name]
            print(
                f"  [{mk} | {mode_name}] Acc={ms['accuracy']*100:.1f}% ({ms['correct']}/60) "
                f"MacroF1={ms['macro_f1']*100:.1f}% "
                f"FSR={ms['false_supported_rate']*100:.1f}% ({ms['false_supported_count']}/39) "
                f"FCR={ms['false_contradicted_rate']*100:.1f}% ({ms['false_contradicted_count']}/39) "
                f"Insuf={ms['insufficient_pred_count']}/60"
            )

    # Also compute pair-level label frequencies
    pair_label_dist = {}
    for mk in ("minilm", "deberta_fp32"):
        cnt = Counter(p["predicted_label"] for p in worker_outputs[mk]["pairs"] if p["status"] == "ok")
        total = sum(cnt.values())
        pair_label_dist[mk] = {
            "counts": {l: cnt.get(l, 0) for l in NLI_LABELS},
            "rates": {l: round(cnt.get(l, 0) / total, 4) if total else 0.0 for l in NLI_LABELS},
            "total": total,
        }

    # Build claim-level diff (primary: exp_m1_6_with_arith)
    m_main = {x["id"]: x for x in replays["minilm"]["exp_m1_6_with_arith"]}
    d_main = {x["id"]: x for x in replays["deberta_fp32"]["exp_m1_6_with_arith"]}
    improved = []
    regressed = []
    changed_same_correctness = []
    for c in frozen_claims:
        cid = c["id"]
        mv, dv, gt = m_main[cid]["predicted_verdict"], d_main[cid]["predicted_verdict"], c["expected_verdict"]
        mc, dc = m_main[cid]["correct"], d_main[cid]["correct"]
        if not mc and dc:
            improved.append({"id": cid, "gt": gt, "minilm": mv, "deberta": dv, "minilm_reason": m_main[cid]["reason_codes"], "deberta_reason": d_main[cid]["reason_codes"]})
        elif mc and not dc:
            regressed.append({"id": cid, "gt": gt, "minilm": mv, "deberta": dv, "minilm_reason": m_main[cid]["reason_codes"], "deberta_reason": d_main[cid]["reason_codes"]})
        elif mv != dv:
            changed_same_correctness.append({"id": cid, "gt": gt, "minilm": mv, "deberta": dv, "minilm_reason": m_main[cid]["reason_codes"], "deberta_reason": d_main[cid]["reason_codes"]})

    # Write EXP01_NLI_PREDICTIONS.csv (one row per claim-evidence pair, plus 17 zero-evidence claims)
    csv_path = REPO_ROOT / "EXP01_NLI_PREDICTIONS.csv"
    fieldnames = [
        "claim_id",
        "doc_key",
        "category",
        "ground_truth_verdict",
        "expected_page",
        "atomic_index",
        "has_evidence",
        "window_id",
        "evidence_page",
        "minilm_saved_label",
        "minilm_saved_p_entail",
        "minilm_saved_p_contra",
        "minilm_saved_p_neutral",
        "minilm_pred_label",
        "minilm_p_entail",
        "minilm_p_contra",
        "minilm_p_neutral",
        "minilm_raw_tokens",
        "minilm_eff_tokens",
        "minilm_truncated",
        "minilm_latency_ms",
        "minilm_status",
        "deberta_pred_label",
        "deberta_p_entail",
        "deberta_p_contra",
        "deberta_p_neutral",
        "deberta_raw_tokens",
        "deberta_eff_tokens",
        "deberta_truncated",
        "deberta_latency_ms",
        "deberta_status",
        "minilm_claim_verdict_m16",
        "minilm_claim_correct_m16",
        "minilm_claim_reason_m16",
        "deberta_claim_verdict_m16",
        "deberta_claim_correct_m16",
        "deberta_claim_reason_m16",
        "claim_text",
        "evidence_text",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for c in frozen_claims:
            cid = c["id"]
            mm = m_main[cid]
            dm = d_main[cid]
            emitted_any = False
            for comp in c["claims"]:
                for atom in comp["atomic_claims"]:
                    for ev in atom["evidence_items"]:
                        emitted_any = True
                        m = minilm_lookup[(cid, atom["claim_index"], ev["window_id"])]
                        d = deberta_lookup[(cid, atom["claim_index"], ev["window_id"])]
                        saved = ev["saved_nli_scores"]
                        w.writerow(
                            {
                                "claim_id": cid,
                                "doc_key": c["doc_key"],
                                "category": c["category"],
                                "ground_truth_verdict": c["expected_verdict"],
                                "expected_page": c["expected_page"],
                                "atomic_index": atom["claim_index"],
                                "has_evidence": True,
                                "window_id": ev["window_id"],
                                "evidence_page": ev["page_number"],
                                "minilm_saved_label": ev["saved_nli_label"],
                                "minilm_saved_p_entail": saved["entailment"],
                                "minilm_saved_p_contra": saved["contradiction"],
                                "minilm_saved_p_neutral": saved["neutral"],
                                "minilm_pred_label": m["predicted_label"],
                                "minilm_p_entail": m["p_entailment"],
                                "minilm_p_contra": m["p_contradiction"],
                                "minilm_p_neutral": m["p_neutral"],
                                "minilm_raw_tokens": m["raw_token_len"],
                                "minilm_eff_tokens": m["effective_token_len"],
                                "minilm_truncated": m["truncated"],
                                "minilm_latency_ms": m["latency_ms"],
                                "minilm_status": m["status"],
                                "deberta_pred_label": d["predicted_label"],
                                "deberta_p_entail": d["p_entailment"],
                                "deberta_p_contra": d["p_contradiction"],
                                "deberta_p_neutral": d["p_neutral"],
                                "deberta_raw_tokens": d["raw_token_len"],
                                "deberta_eff_tokens": d["effective_token_len"],
                                "deberta_truncated": d["truncated"],
                                "deberta_latency_ms": d["latency_ms"],
                                "deberta_status": d["status"],
                                "minilm_claim_verdict_m16": mm["predicted_verdict"],
                                "minilm_claim_correct_m16": mm["correct"],
                                "minilm_claim_reason_m16": mm["reason_codes"],
                                "deberta_claim_verdict_m16": dm["predicted_verdict"],
                                "deberta_claim_correct_m16": dm["correct"],
                                "deberta_claim_reason_m16": dm["reason_codes"],
                                "claim_text": atom["claim_text"],
                                "evidence_text": ev["text"],
                            }
                        )
            if not emitted_any:
                w.writerow(
                    {
                        "claim_id": cid,
                        "doc_key": c["doc_key"],
                        "category": c["category"],
                        "ground_truth_verdict": c["expected_verdict"],
                        "expected_page": c["expected_page"],
                        "atomic_index": 0,
                        "has_evidence": False,
                        "window_id": "",
                        "evidence_page": "",
                        "minilm_saved_label": "",
                        "minilm_saved_p_entail": "",
                        "minilm_saved_p_contra": "",
                        "minilm_saved_p_neutral": "",
                        "minilm_pred_label": "",
                        "minilm_p_entail": "",
                        "minilm_p_contra": "",
                        "minilm_p_neutral": "",
                        "minilm_raw_tokens": "",
                        "minilm_eff_tokens": "",
                        "minilm_truncated": "",
                        "minilm_latency_ms": "",
                        "minilm_status": "no_evidence",
                        "deberta_pred_label": "",
                        "deberta_p_entail": "",
                        "deberta_p_contra": "",
                        "deberta_p_neutral": "",
                        "deberta_raw_tokens": "",
                        "deberta_eff_tokens": "",
                        "deberta_truncated": "",
                        "deberta_latency_ms": "",
                        "deberta_status": "no_evidence",
                        "minilm_claim_verdict_m16": mm["predicted_verdict"],
                        "minilm_claim_correct_m16": mm["correct"],
                        "minilm_claim_reason_m16": mm["reason_codes"],
                        "deberta_claim_verdict_m16": dm["predicted_verdict"],
                        "deberta_claim_correct_m16": dm["correct"],
                        "deberta_claim_reason_m16": dm["reason_codes"],
                        "claim_text": c["claim"],
                        "evidence_text": "",
                    }
                )

    # Also compute subset metrics for the 43 claims that actually have >=1 kept window
    ev_claim_ids = {
        c["id"]
        for c in frozen_claims
        if any(ev for comp in c["claims"] for atom in comp["atomic_claims"] for ev in atom["evidence_items"])
    }
    subset_43 = {}
    for mk in ("minilm", "deberta_fp32"):
        r = [x for x in replays[mk]["exp_m1_6_with_arith"] if x["id"] in ev_claim_ids]
        subset_43[mk] = _compute_verdict_metrics(
            [x["expected_verdict"] for x in r], [x["predicted_verdict"] for x in r]
        )

    # Write EXP01_CONFUSION_MATRICES.json
    cm_path = REPO_ROOT / "EXP01_CONFUSION_MATRICES.json"
    summary_json = {
        "experiment": "EXP01_NLI_COMPARISON",
        "trace_source": str(TRACE_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "dataset_sha256": trace["metadata"]["dataset_sha256"],
        "total_claims": len(frozen_claims),
        "claims_with_evidence": len(ev_claim_ids),
        "claims_without_evidence": len(frozen_claims) - len(ev_claim_ids),
        "total_pairs": worker_outputs["minilm"]["total_pairs"],
        "policy_profile_primary": "experimental_m1_6",
        "policy_thresholds": trace["metadata"]["policy_thresholds"],
        "minilm_parity_check": {
            "max_abs_prob_diff": round(max_prob_diff, 6),
            "label_mismatches": label_mismatches,
        },
        "models": {
            mk: {
                k: v
                for k, v in worker_outputs[mk].items()
                if k != "pairs"
            }
            for mk in ("minilm", "deberta_fp32")
        },
        "pair_label_distribution": pair_label_dist,
        "claim_metrics_60": metrics_summary,
        "claim_metrics_43_with_evidence_m16": subset_43,
        "delta_exp_m1_6_with_arith": {
            "improved_count": len(improved),
            "improved_claims": improved,
            "regressed_count": len(regressed),
            "regressed_claims": regressed,
            "changed_same_correctness": changed_same_correctness,
        },
    }
    cm_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"\nWrote {csv_path.name} and {cm_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=list(MODELS.keys()))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reuse-workers", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run_worker(args.worker, args.out)
    else:
        orchestrate(reuse_workers=args.reuse_workers)


if __name__ == "__main__":
    main()
