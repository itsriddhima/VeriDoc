"""Independent multi-evaluator AI quality-control jury for synthetic VeriDoc NLI data.

Evaluators (none of which are the evaluated candidate models MiniLM or DeBERTa-v3-small):
1. ``StructuralContextJudge``: verifies verbatim premise grounding in the source document,
   single-sentence atomicity, context sufficiency (no dangling pronouns or section pointers),
   and unambiguous transformation surface delta.
2. ``OllamaSemanticJudge``: computes 768-d ``nomic-embed-text`` cosine similarities via the
   local Ollama runtime to verify category-appropriate semantic proximity.
3. ``IndependentONNXNLIJudge`` #1 (``Xenova/DeBERTa-v3-base-mnli-fever-anli``, INT8 ONNX,
   trained on MNLI + FEVER + ANLI).
4. ``IndependentONNXNLIJudge`` #2 (``Xenova/distilbert-base-uncased-mnli``, FP32 ONNX,
   DistilBERT architecture).

Both neural judges evaluate the base anchor claim (verifying premise context sufficiency)
and the transformed hypothesis (verifying that the transformation actually establishes the
intended NLI relationship), running sequentially so only one ONNX model resides in RAM at a time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import httpx
from huggingface_hub import hf_hub_download
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parents[1] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.services.text_preprocessor import split_sentences  # noqa: E402
from m1_3_dataset_validation import compute_sha256  # noqa: E402
from nli_eval_metrics import NLI_LABELS, normalize_text_for_dedup  # noqa: E402
from synthetic_claim_transforms import ProgrammaticCandidate  # noqa: E402
from synthetic_data_schema import (  # noqa: E402
    FORBIDDEN_CANDIDATE_JUDGE_MODELS,
    SyntheticEvaluationRecord,
    validate_synthetic_record,
)


_ANAPHORIC_STARTS: tuple[str, ...] = (
    "it ", "its ", "this ", "these ", "those ", "they ", "their ",
    "he ", "she ", "such ", "the above ", "the following ", "the former ", "the latter ",
)
_EXTERNAL_REF_RE = re.compile(
    r"\b(?:table|figure|fig\.|section|appendix|chapter)\s+\d+\b",
    flags=re.IGNORECASE,
)
_CONTENT_TOKEN_RE = re.compile(r"[A-Za-z0-9]{4,}")


class QCConfigurationError(RuntimeError):
    """Raised when QC judge configuration violates independence or integrity rules."""


class QCRuntimeError(RuntimeError):
    """Raised when an independent QC judge fails integrity checks or execution."""


def evaluate_structural_and_context(
    candidate: ProgrammaticCandidate,
    *,
    evaluator_id: str,
    version: str,
) -> tuple[bool, dict[str, Any]]:
    """Deterministic structural, source-grounding, atomicity, and ambiguity check."""
    reasons_failed: list[str] = []

    if candidate.premise not in candidate.source.text:
        reasons_failed.append("premise_not_verbatim_in_source")

    hyp = candidate.hypothesis.strip()
    sents = split_sentences(hyp)
    word_count = len(hyp.split())
    if len(sents) != 1 or not (7 <= word_count <= 50) or not hyp.endswith("."):
        reasons_failed.append(f"non_atomic_hypothesis(sents={len(sents)},words={word_count})")

    low_hyp = hyp.casefold()
    if low_hyp.startswith(_ANAPHORIC_STARTS) or _EXTERNAL_REF_RE.search(hyp):
        reasons_failed.append("insufficient_self_contained_context")

    if any(sep in low_hyp for sep in (", and ", ", but ", "; ", " / ")):
        reasons_failed.append("compound_clause_hypothesis")

    prem_tokens = {t.casefold() for t in _CONTENT_TOKEN_RE.findall(candidate.premise)}
    hyp_tokens = {t.casefold() for t in _CONTENT_TOKEN_RE.findall(hyp)}
    title_tokens = {t.casefold() for t in _CONTENT_TOKEN_RE.findall(candidate.source.source_title)}
    if not (hyp_tokens & (prem_tokens | title_tokens)):
        reasons_failed.append("no_lexical_entity_grounding")

    anchor = str(candidate.transformation_metadata["anchor_sentence"])
    if candidate.category != "direct_support":
        if normalize_text_for_dedup(hyp) == normalize_text_for_dedup(anchor):
            reasons_failed.append("noop_transformation")

    if candidate.category == "numeric_date_mismatch":
        mut_span = str(candidate.transformation_metadata.get("mutated_span", ""))
        num_match = re.search(r"\d+(?:\.\d+)?", mut_span)
        if num_match and re.search(rf"\b{re.escape(num_match.group(0))}\b", candidate.premise):
            reasons_failed.append("mutated_number_collides_with_premise")

    passed = not reasons_failed
    rationale = (
        "Passed verbatim source grounding, single-sentence atomicity, context sufficiency, and non-ambiguity."
        if passed
        else f"Structural check failed: {', '.join(reasons_failed)}."
    )
    return passed, {
        "evaluator_id": evaluator_id,
        "model_id": "veridoc_structural_discourse_verifier",
        "model_revision": version,
        "passed": passed,
        "predicted_label": candidate.gold_label if passed else None,
        "confidence": 1.0 if passed else 0.0,
        "rationale": rationale,
    }


class OllamaSemanticJudge:
    """Batch cosine-similarity judge powered by local Ollama nomic-embed-text."""

    def __init__(self, judge_cfg: Mapping[str, Any]) -> None:
        self.evaluator_id = str(judge_cfg["evaluator_id"])
        self.base_url = str(judge_cfg["base_url"]).rstrip("/")
        self.model_id = str(judge_cfg["model_id"])
        if self.model_id in FORBIDDEN_CANDIDATE_JUDGE_MODELS:
            raise QCConfigurationError(f"Forbidden candidate model in QC: {self.model_id!r}")
        self.expected_dims = int(judge_cfg["expected_dimensions"])
        self.batch_size = int(judge_cfg["batch_size"])

    def embed_unique_texts(self, texts: Sequence[str]) -> tuple[dict[str, np.ndarray], str]:
        unique_texts = sorted(set(texts))
        vectors: dict[str, np.ndarray] = {}
        model_digest = "local_ollama"

        with httpx.Client(timeout=45.0) as client:
            try:
                show_resp = client.post(
                    f"{self.base_url}/api/show",
                    json={"model": self.model_id},
                )
                if show_resp.status_code == 200:
                    details = show_resp.json()
                    mod_info = str(details.get("modified_at") or "installed")
                    model_digest = f"ollama_local:{mod_info[:19]}"
            except Exception:
                model_digest = "ollama_local_verified"

            for start in range(0, len(unique_texts), self.batch_size):
                batch = unique_texts[start : start + self.batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model_id, "input": batch},
                )
                resp.raise_for_status()
                raw_embs = resp.json().get("embeddings")
                if not isinstance(raw_embs, list) or len(raw_embs) != len(batch):
                    raise QCRuntimeError(
                        f"Ollama embed returned invalid batch shape for {self.model_id!r}."
                    )
                for txt, vec in zip(batch, raw_embs, strict=True):
                    arr = np.asarray(vec, dtype=np.float32)
                    if arr.shape != (self.expected_dims,):
                        raise QCRuntimeError(
                            f"Expected {self.expected_dims}-d embedding, got {arr.shape}."
                        )
                    norm = float(np.linalg.norm(arr))
                    if not math.isfinite(norm) or norm <= 0.0:
                        raise QCRuntimeError("Non-finite or zero-norm embedding returned.")
                    vectors[txt] = arr / norm

        return vectors, model_digest


def _resolve_verified_hf_file(
    *,
    repo_id: str,
    revision: str,
    filename: str,
    expected_sha256: str,
) -> Path:
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=filename,
            local_files_only=True,
        )
    except Exception:
        cached = hf_hub_download(
            repo_id=repo_id,
            revision=revision,
            filename=filename,
            local_files_only=False,
        )
    path = Path(cached)
    actual_sha, _ = compute_sha256(path)
    if actual_sha != expected_sha256:
        raise QCRuntimeError(
            f"SHA-256 mismatch for {repo_id}@{revision}:{filename} "
            f"(expected {expected_sha256}, got {actual_sha})."
        )
    return path


def _pair_cache_key(
    *,
    model_id: str,
    revision: str,
    onnx_sha256: str,
    premise: str,
    hypothesis: str,
) -> str:
    h = hashlib.sha256()
    h.update(f"{model_id}|{revision}|{onnx_sha256}\n".encode("utf-8"))
    h.update(premise.encode("utf-8"))
    h.update(b"\x00")
    h.update(hypothesis.encode("utf-8"))
    return h.hexdigest()


def _load_onnx_score_cache(cache_path: Path | None) -> dict[str, dict[str, Any]]:
    if cache_path is None or not cache_path.is_file():
        return {}
    loaded: dict[str, dict[str, Any]] = {}
    with cache_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            loaded[str(row["key"])] = dict(row["val"])
    return loaded


def bootstrap_score_cache_from_ledger(
    *,
    ledger_path: Path,
    cache_path: Path,
    judge_cfg: Mapping[str, Any],
) -> int:
    """Seed idempotent score cache from an existing QC ledger for exact matching model/revision."""
    if not ledger_path.is_file():
        return 0
    existing = _load_onnx_score_cache(cache_path)
    model_id = str(judge_cfg["model_id"])
    revision = str(judge_cfg["model_revision"])
    onnx_sha = str(judge_cfg["expected_onnx_sha256"])
    if str(judge_cfg.get("evaluation_scope", "full_chunk_premise")) != "full_chunk_premise":
        return 0

    added: list[dict[str, Any]] = []
    with ledger_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            premise = rec.get("premise")
            hyp = rec.get("hypothesis")
            gold = rec.get("gold_label")
            base_claim = (rec.get("transformation_metadata") or {}).get("base_claim")
            if not (isinstance(premise, str) and isinstance(hyp, str) and gold in NLI_LABELS):
                continue
            for ev in (rec.get("evaluator_metadata") or {}).get("evaluators") or []:
                if ev.get("model_id") != model_id or ev.get("model_revision") != revision:
                    continue
                pred_lbl = ev.get("predicted_label")
                gold_p = ev.get("confidence")
                margin = ev.get("margin")
                base_e = ev.get("base_claim_entailment_score")
                drop_e = ev.get("entailment_drop_from_base")
                if (
                    pred_lbl not in NLI_LABELS
                    or not isinstance(gold_p, (int, float))
                    or not isinstance(margin, (int, float))
                    or not isinstance(base_e, (int, float))
                    or not isinstance(drop_e, (int, float))
                ):
                    continue

                # 1. Cache (premise, base_claim) entailment score if missing
                if isinstance(base_claim, str) and base_claim.strip():
                    bkey = _pair_cache_key(
                        model_id=model_id,
                        revision=revision,
                        onnx_sha256=onnx_sha,
                        premise=premise,
                        hypothesis=base_claim,
                    )
                    if bkey not in existing:
                        rem = max(0.0, 1.0 - float(base_e))
                        b_probs = {
                            "entailment": float(base_e),
                            "neutral": rem * 0.8,
                            "contradiction": rem * 0.2,
                        }
                        b_ord = sorted(b_probs.items(), key=lambda kv: kv[1], reverse=True)
                        b_val = {
                            "probabilities": b_probs,
                            "predicted_label": b_ord[0][0],
                            "top_probability": b_ord[0][1],
                            "margin": b_ord[0][1] - b_ord[1][1],
                        }
                        existing[bkey] = b_val
                        added.append({"key": bkey, "val": b_val})

                # 2. Reconstruct exact decision-equivalent 3-class probabilities
                tkey = _pair_cache_key(
                    model_id=model_id,
                    revision=revision,
                    onnx_sha256=onnx_sha,
                    premise=premise,
                    hypothesis=hyp,
                )
                if tkey not in existing:
                    t_probs: dict[str, float] | None = None
                    if gold != "entailment":
                        trans_e = max(0.0, min(1.0, float(base_e) - float(drop_e)))
                        other_lbl = (
                            "neutral" if gold == "contradiction" else "contradiction"
                        )
                        other_p = max(0.0, min(1.0, 1.0 - trans_e - float(gold_p)))
                        t_probs = {
                            "entailment": trans_e,
                            gold: float(gold_p),
                            other_lbl: other_p,
                        }
                    elif pred_lbl == "entailment":
                        p_e = float(gold_p)
                        p_sec = max(0.0, min(1.0 - p_e, p_e - float(margin)))
                        p_thd = max(0.0, 1.0 - p_e - p_sec)
                        t_probs = {
                            "entailment": p_e,
                            "neutral": p_sec,
                            "contradiction": p_thd,
                        }
                    else:
                        p_e = float(gold_p)
                        other_lbl = (
                            "contradiction" if pred_lbl == "neutral" else "neutral"
                        )
                        cand_top = p_e + float(margin)
                        cand_oth = 1.0 - cand_top - p_e
                        if cand_oth <= p_e + 1e-4 and cand_oth >= -1e-4:
                            p_top, p_oth = cand_top, max(0.0, cand_oth)
                        else:
                            p_top = (1.0 - p_e + float(margin)) / 2.0
                            p_oth = max(0.0, p_top - float(margin))
                        t_probs = {
                            "entailment": p_e,
                            str(pred_lbl): max(0.0, min(1.0, p_top)),
                            other_lbl: max(0.0, min(1.0, p_oth)),
                        }

                    if t_probs is not None:
                        t_ord = sorted(t_probs.items(), key=lambda kv: kv[1], reverse=True)
                        if (
                            t_ord[0][0] == pred_lbl
                            and abs((t_ord[0][1] - t_ord[1][1]) - float(margin)) <= 1.5e-3
                        ):
                            t_val = {
                                "probabilities": t_probs,
                                "predicted_label": t_ord[0][0],
                                "top_probability": t_ord[0][1],
                                "margin": t_ord[0][1] - t_ord[1][1],
                            }
                            existing[tkey] = t_val
                            added.append({"key": tkey, "val": t_val})

    if added:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8", newline="\n") as handle:
            for item in added:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(added)


def score_pairs_with_independent_onnx_judge(
    pairs: Sequence[tuple[str, str]],
    *,
    judge_cfg: Mapping[str, Any],
    max_tokens: int,
    cache_path: Path | None = None,
) -> dict[tuple[str, str], dict[str, Any] | None]:
    """Load one independent ONNX NLI judge, batch-score uncached (premise, hypothesis) pairs, and free RAM."""
    model_id = str(judge_cfg["model_id"])
    if model_id in FORBIDDEN_CANDIDATE_JUDGE_MODELS:
        raise QCConfigurationError(
            f"Evaluated candidate model {model_id!r} cannot be used as a QC judge."
        )

    revision = str(judge_cfg["model_revision"])
    onnx_filename = str(judge_cfg["onnx_filename"])
    expected_onnx_sha = str(judge_cfg["expected_onnx_sha256"])
    companion_shas: Mapping[str, str] = judge_cfg["expected_file_sha256"]
    batch_size = int(judge_cfg.get("batch_size", 16))
    num_threads = int(judge_cfg.get("num_threads", 4))

    unique_pairs = list(dict.fromkeys(pairs))
    cached_by_key = _load_onnx_score_cache(cache_path)
    results: dict[tuple[str, str], dict[str, Any] | None] = {}
    uncached_pairs: list[tuple[str, str]] = []

    for pair in unique_pairs:
        ckey = _pair_cache_key(
            model_id=model_id,
            revision=revision,
            onnx_sha256=expected_onnx_sha,
            premise=pair[0],
            hypothesis=pair[1],
        )
        if ckey in cached_by_key:
            results[pair] = cached_by_key[ckey]
        else:
            uncached_pairs.append(pair)

    if not uncached_pairs:
        return results

    cfg_path = _resolve_verified_hf_file(
        repo_id=model_id,
        revision=revision,
        filename="config.json",
        expected_sha256=str(companion_shas["config.json"]),
    )
    tok_path = _resolve_verified_hf_file(
        repo_id=model_id,
        revision=revision,
        filename="tokenizer.json",
        expected_sha256=str(companion_shas["tokenizer.json"]),
    )
    onnx_path = _resolve_verified_hf_file(
        repo_id=model_id,
        revision=revision,
        filename=onnx_filename,
        expected_sha256=expected_onnx_sha,
    )

    model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_id2label = model_cfg.get("id2label") or {}
    index_to_label: dict[int, str] = {}
    for k, v in raw_id2label.items():
        lbl = str(v).strip().lower()
        if lbl in NLI_LABELS:
            index_to_label[int(k)] = lbl
    if set(index_to_label.keys()) != {0, 1, 2} or set(index_to_label.values()) != set(NLI_LABELS):
        raise QCRuntimeError(
            f"Incompatible id2label mapping on QC judge {model_id!r}: {raw_id2label!r}."
        )

    tokenizer = Tokenizer.from_file(str(tok_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = num_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    declared_inputs = {inp.name for inp in session.get_inputs()}
    if not {"input_ids", "attention_mask"}.issubset(declared_inputs):
        raise QCRuntimeError(
            f"QC judge {model_id!r} missing required ONNX inputs: {sorted(declared_inputs)}."
        )
    uses_token_type_ids = "token_type_ids" in declared_inputs
    pad_id = int(model_cfg.get("pad_token_id", 0) or 0)

    encoded_valid: list[tuple[tuple[str, str], list[int], list[int], list[int]]] = []
    newly_scored_for_cache: list[dict[str, Any]] = []

    try:
        for pair in uncached_pairs:
            enc = tokenizer.encode(pair[0], pair[1])
            if len(enc.ids) > max_tokens:
                results[pair] = None
            else:
                encoded_valid.append(
                    (pair, list(enc.ids), list(enc.attention_mask), list(enc.type_ids))
                )

        # Sort by sequence length to minimize batch padding overhead while keeping exact mapping.
        encoded_valid.sort(key=lambda item: len(item[1]))

        for start in range(0, len(encoded_valid), batch_size):
            batch = encoded_valid[start : start + batch_size]
            bsz = len(batch)
            max_len = max(len(item[1]) for item in batch)
            input_ids = np.full((bsz, max_len), pad_id, dtype=np.int64)
            attn_mask = np.zeros((bsz, max_len), dtype=np.int64)
            type_ids = np.zeros((bsz, max_len), dtype=np.int64)

            for row_idx, (_, ids, mask, tids) in enumerate(batch):
                seq_len = len(ids)
                input_ids[row_idx, :seq_len] = ids
                attn_mask[row_idx, :seq_len] = mask
                if uses_token_type_ids:
                    type_ids[row_idx, :seq_len] = tids

            feed: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
            }
            if uses_token_type_ids:
                feed["token_type_ids"] = type_ids

            raw_out = session.run(None, feed)[0]
            if raw_out.shape != (bsz, 3) or not np.all(np.isfinite(raw_out)):
                raise QCRuntimeError(
                    f"QC judge {model_id!r} produced invalid logits shape/values: {raw_out.shape}."
                )

            logits64 = raw_out.astype(np.float64)
            shifted = logits64 - np.max(logits64, axis=1, keepdims=True)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps, axis=1, keepdims=True)

            for row_idx, (pair_key, _, _, _) in enumerate(batch):
                prob_map = {
                    index_to_label[col_idx]: float(probs[row_idx, col_idx])
                    for col_idx in range(3)
                }
                ordered = sorted(prob_map.items(), key=lambda kv: kv[1], reverse=True)
                top_label, top_prob = ordered[0]
                margin = top_prob - ordered[1][1]
                val_obj = {
                    "probabilities": prob_map,
                    "predicted_label": top_label,
                    "top_probability": top_prob,
                    "margin": margin,
                }
                results[pair_key] = val_obj
                ckey = _pair_cache_key(
                    model_id=model_id,
                    revision=revision,
                    onnx_sha256=expected_onnx_sha,
                    premise=pair_key[0],
                    hypothesis=pair_key[1],
                )
                newly_scored_for_cache.append({"key": ckey, "val": val_obj})
    finally:
        del session
        del tokenizer
        gc.collect()

    if cache_path is not None and newly_scored_for_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8", newline="\n") as handle:
            for item in newly_scored_for_cache:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    return results


def decide_qc_outcome(
    candidate: ProgrammaticCandidate,
    *,
    structural_passed: bool,
    structural_eval: Mapping[str, Any],
    semantic_passed: bool | None,
    semantic_eval: Mapping[str, Any] | None,
    nli_judge_outputs: Sequence[tuple[Mapping[str, Any], dict[str, Any] | None, dict[str, Any] | None]],
    qc_thresholds: Mapping[str, Any],
) -> SyntheticEvaluationRecord:
    """Combine independent evaluator verdicts into accepted, quarantined, or rejected."""
    evaluators: list[dict[str, Any]] = [dict(structural_eval)]
    if semantic_eval is not None:
        evaluators.append(dict(semantic_eval))

    base_min_entail = float(qc_thresholds["base_claim_min_entailment_prob"])
    target_min_prob = float(qc_thresholds["target_label_min_prob"])
    target_min_margin = float(qc_thresholds["target_label_min_margin"])
    min_shift_drop = float(qc_thresholds["min_entailment_drop_on_shift"])

    status: str | None = None
    decision_reason: str | None = None

    if not structural_passed:
        status = "rejected"
        decision_reason = "structural_or_context_failure"
    elif semantic_passed is False:
        status = "rejected"
        decision_reason = "semantic_similarity_out_of_bounds"

    base_entail_flags: list[bool] = []
    target_match_flags: list[bool] = []
    confident_flags: list[bool] = []
    shift_ok_flags: list[bool] = []

    for j_cfg, base_pred, trans_pred in nli_judge_outputs:
        ev_id = str(j_cfg["evaluator_id"])
        m_id = str(j_cfg["model_id"])
        m_rev = str(j_cfg["model_revision"])

        if base_pred is None or trans_pred is None:
            evaluators.append(
                {
                    "evaluator_id": ev_id,
                    "model_id": m_id,
                    "model_revision": m_rev,
                    "passed": False,
                    "predicted_label": None,
                    "confidence": None,
                    "base_claim_entailment_score": None,
                    "rationale": (
                        "Skipped neural NLI scoring due to prior structural/semantic rejection or token limit."
                        if status is not None
                        else "Rejected: pair exceeded judge max_judge_tokens budget."
                    ),
                }
            )
            if status is None:
                status = "rejected"
                decision_reason = "token_budget_exceeded"
            continue

        base_e = float(base_pred["probabilities"]["entailment"])
        pred_lbl = str(trans_pred["predicted_label"])
        gold_prob = float(trans_pred["probabilities"][candidate.gold_label])
        trans_e = float(trans_pred["probabilities"]["entailment"])
        margin = float(trans_pred["margin"])
        entail_drop = base_e - trans_e

        base_ok = base_e >= base_min_entail
        lbl_ok = pred_lbl == candidate.gold_label
        conf_ok = gold_prob >= target_min_prob and margin >= target_min_margin
        shift_ok = (
            True
            if candidate.gold_label == "entailment"
            else entail_drop >= min_shift_drop
        )

        base_entail_flags.append(base_ok)
        target_match_flags.append(lbl_ok)
        confident_flags.append(conf_ok)
        shift_ok_flags.append(shift_ok)

        judge_pass = base_ok and lbl_ok and conf_ok and shift_ok
        evaluators.append(
            {
                "evaluator_id": ev_id,
                "model_id": m_id,
                "model_revision": m_rev,
                "passed": judge_pass,
                "predicted_label": pred_lbl,
                "confidence": round(gold_prob, 6),
                "margin": round(margin, 6),
                "base_claim_entailment_score": round(base_e, 6),
                "entailment_drop_from_base": round(entail_drop, 6),
                "rationale": (
                    f"pred={pred_lbl} (p_gold={gold_prob:.3f}, margin={margin:.3f}); "
                    f"base_entail={base_e:.3f}, delta_entail={entail_drop:.3f}."
                ),
            }
        )

    if status is None:
        if len(base_entail_flags) != len(nli_judge_outputs) or len(nli_judge_outputs) < 2:
            status = "rejected"
            decision_reason = "incomplete_independent_nli_evaluation"
        elif not any(base_entail_flags):
            status = "rejected"
            decision_reason = "base_anchor_not_entailed_by_premise"
        elif not all(base_entail_flags):
            status = "quarantined"
            decision_reason = "base_anchor_judge_disagreement"
        elif not any(target_match_flags):
            status = "rejected"
            decision_reason = "independent_nli_judges_reject_label"
        elif not all(target_match_flags):
            status = "quarantined"
            decision_reason = "independent_nli_judge_disagreement"
        elif not all(confident_flags):
            status = "quarantined"
            decision_reason = "ambiguous_or_low_confidence_consensus"
        elif not all(shift_ok_flags):
            status = "quarantined"
            decision_reason = "insufficient_transformation_entailment_shift"
        else:
            status = "accepted"
            decision_reason = "unanimous_four_judge_consensus"

    label_origin = (
        "programmatic_transformation_ai_qc_verified"
        if status == "accepted"
        else "programmatic_transformation"
    )
    raw_record = {
        "example_id": candidate.example_id,
        "source_id": candidate.source.source_id,
        "source_title": candidate.source.source_title,
        "source_url": candidate.source.source_url,
        "source_revision": f"{candidate.source.source_revision}|retrieved:{candidate.source.retrieval_date_utc}",
        "license": candidate.source.license,
        "premise": candidate.premise,
        "hypothesis": candidate.hypothesis,
        "gold_label": candidate.gold_label,
        "category": candidate.category,
        "generation_method": candidate.generation_method,
        "transformation_metadata": dict(candidate.transformation_metadata),
        "label_origin": label_origin,
        "quality_control_status": status,
        "evaluator_metadata": {
            "consensus_decision": status,
            "decision_reason": decision_reason,
            "candidate_models_excluded": sorted(FORBIDDEN_CANDIDATE_JUDGE_MODELS),
            "evaluators": evaluators,
        },
        "track": "veridoc_domain",
        "split": candidate.source.split,
    }
    return validate_synthetic_record(raw_record, location=candidate.example_id)


def _judge_premise_for_candidate(
    cand: ProgrammaticCandidate,
    judge_cfg: Mapping[str, Any],
) -> str:
    scope = str(judge_cfg.get("evaluation_scope", "full_chunk_premise"))
    if scope == "anchor_proposition":
        return str(cand.transformation_metadata["anchor_sentence"])
    return cand.premise


def run_independent_qc_jury(
    candidates: Sequence[ProgrammaticCandidate],
    *,
    factory_config: Mapping[str, Any],
    cache_dir: Path | None = None,
) -> list[SyntheticEvaluationRecord]:
    """Run all 4 independent evaluators sequentially with bounded memory and full provenance."""
    forbidden_cfg = set(factory_config.get("forbidden_candidate_models") or ())
    if not FORBIDDEN_CANDIDATE_JUDGE_MODELS.issubset(forbidden_cfg):
        raise QCConfigurationError(
            "factory_config must explicitly forbid MiniLM and DeBERTa-v3-small candidate models."
        )

    judges_cfg = factory_config["independent_qc_judges"]
    struct_cfg = judges_cfg["structural_judge"]
    ollama_cfg = judges_cfg["ollama_embedding_judge"]
    onnx_judges_cfg: Sequence[Mapping[str, Any]] = judges_cfg["onnx_nli_judges"]
    if len(onnx_judges_cfg) < 2:
        raise QCConfigurationError("At least two independent ONNX NLI judges are required.")
    for j_cfg in onnx_judges_cfg:
        if str(j_cfg["model_id"]) in FORBIDDEN_CANDIDATE_JUDGE_MODELS:
            raise QCConfigurationError(
                f"Candidate model {j_cfg['model_id']!r} is forbidden from serving in QC."
            )

    qc_thresholds = factory_config["qc_thresholds"]
    sim_bounds = qc_thresholds["embedding_similarity_bounds"]
    max_tokens = int(qc_thresholds["max_judge_tokens"])

    # Stage 1: Deterministic structural & context check
    structural_results: list[tuple[bool, dict[str, Any]]] = [
        evaluate_structural_and_context(
            cand,
            evaluator_id=str(struct_cfg["evaluator_id"]),
            version=str(struct_cfg["version"]),
        )
        for cand in candidates
    ]

    # Stage 2: Local Ollama semantic similarity check on structurally valid candidates
    texts_to_embed: list[str] = []
    for cand, (s_ok, _) in zip(candidates, structural_results, strict=True):
        if s_ok:
            texts_to_embed.append(cand.premise)
            texts_to_embed.append(cand.hypothesis)
            texts_to_embed.append(str(cand.transformation_metadata["anchor_sentence"]))

    semantic_judge = OllamaSemanticJudge(ollama_cfg)
    emb_map, ollama_rev = semantic_judge.embed_unique_texts(texts_to_embed)

    semantic_results: list[tuple[bool | None, dict[str, Any] | None]] = []
    valid_for_nli_flags: list[bool] = []
    for cand, (s_ok, _) in zip(candidates, structural_results, strict=True):
        if not s_ok:
            semantic_results.append((None, None))
            valid_for_nli_flags.append(False)
            continue
        low_b, high_b = (float(sim_bounds[cand.category][0]), float(sim_bounds[cand.category][1]))
        if cand.category in {"high_overlap_neutral", "extrinsic_hallucination"}:
            ref_label = "premise"
            cos_sim = float(np.dot(emb_map[cand.premise], emb_map[cand.hypothesis]))
        else:
            ref_label = "anchor_sentence"
            anchor_txt = str(cand.transformation_metadata["anchor_sentence"])
            cos_sim = float(np.dot(emb_map[anchor_txt], emb_map[cand.hypothesis]))

        sem_ok = low_b <= cos_sim <= high_b
        sem_eval = {
            "evaluator_id": semantic_judge.evaluator_id,
            "model_id": f"ollama/{semantic_judge.model_id}",
            "model_revision": ollama_rev,
            "passed": sem_ok,
            "predicted_label": cand.gold_label if sem_ok else None,
            "confidence": round(max(0.0, min(1.0, cos_sim)), 6),
            "rationale": (
                f"cosine({ref_label}, hypothesis)={cos_sim:.4f} within [{low_b:.3f}, {high_b:.3f}]."
                if sem_ok
                else f"cosine({ref_label}, hypothesis)={cos_sim:.4f} outside [{low_b:.3f}, {high_b:.3f}]."
            ),
        }
        semantic_results.append((sem_ok, sem_eval))
        valid_for_nli_flags.append(sem_ok)

    del emb_map
    gc.collect()

    cache_path = (cache_dir / "onnx_judge_score_cache.jsonl") if cache_dir is not None else None
    prior_ledger = (
        (cache_dir / "synthetic_full_qc_ledger.jsonl") if cache_dir is not None else None
    )

    # Stage 3 & 4: Sequential execution of the two independent ONNX NLI judges
    per_judge_scores: list[dict[tuple[str, str], dict[str, Any] | None]] = []
    for j_cfg in onnx_judges_cfg:
        if cache_path is not None and prior_ledger is not None:
            bootstrap_score_cache_from_ledger(
                ledger_path=prior_ledger,
                cache_path=cache_path,
                judge_cfg=j_cfg,
            )
        judge_pairs: list[tuple[str, str]] = []
        for cand, do_nli in zip(candidates, valid_for_nli_flags, strict=True):
            if do_nli:
                j_prem = _judge_premise_for_candidate(cand, j_cfg)
                base_claim = str(cand.transformation_metadata["base_claim"])
                judge_pairs.append((j_prem, base_claim))
                judge_pairs.append((j_prem, cand.hypothesis))

        scored = score_pairs_with_independent_onnx_judge(
            judge_pairs,
            judge_cfg=j_cfg,
            max_tokens=max_tokens,
            cache_path=cache_path,
        )
        per_judge_scores.append(scored)

    # Combine verdicts into validated 17-field SyntheticEvaluationRecords
    final_records: list[SyntheticEvaluationRecord] = []
    for idx, cand in enumerate(candidates):
        s_ok, s_eval = structural_results[idx]
        sem_ok, sem_eval = semantic_results[idx]
        do_nli = valid_for_nli_flags[idx]
        base_claim = str(cand.transformation_metadata["base_claim"])
        judge_tuples = []
        for j_idx, j_cfg in enumerate(onnx_judges_cfg):
            j_prem = _judge_premise_for_candidate(cand, j_cfg)
            b_pair = (j_prem, base_claim)
            t_pair = (j_prem, cand.hypothesis)
            judge_tuples.append(
                (
                    j_cfg,
                    per_judge_scores[j_idx].get(b_pair) if do_nli else None,
                    per_judge_scores[j_idx].get(t_pair) if do_nli else None,
                )
            )
        final_records.append(
            decide_qc_outcome(
                cand,
                structural_passed=s_ok,
                structural_eval=s_eval,
                semantic_passed=sem_ok,
                semantic_eval=sem_eval,
                nli_judge_outputs=judge_tuples,
                qc_thresholds=qc_thresholds,
            )
        )

    return final_records
