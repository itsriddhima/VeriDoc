# VeriDoc Reproducible Baseline Protocol

**Schema version:** `1.0.0`  
**Effective milestone:** Milestone 1 (frozen at clean commit `7b703723c96a733d2cf5a03eb4bef86844485c4f`)

This document defines the mandatory protocol for recording, verifying, and comparing VeriDoc evaluation runs.

---

## 1. Separation of Evaluation Tracks

Runs from different evaluation tracks are **never** mixed in a single aggregate table or treated as interchangeable baselines:

1. **Real-world SEC filing benchmark (`vm_p1_relevance_real_v1`)** — 32 claims across 4 SEC EDGAR Form ARS / Form 10-K PDFs (`SUPPORTED=16`, `CONTRADICTED=8`, `INSUFFICIENT_EVIDENCE=8`). Maintained locally under gitignored `benchmarks/datasets/vm_p1_relevance_real_v1/`. Single annotator (two blind raw-PDF passes); no multi-annotator agreement statistic is claimed.
2. **Synthetic end-to-end diagnostic benchmark (`N = 60`)** — 60 claims across 3 synthetic 6-page PDFs (see [BASELINE_REPORT.md](BASELINE_REPORT.md)).
3. **Isolated model-level NLI benchmarks** — Clean sentence-pair evaluations without PDF extraction, retrieval, windowing, or relevance filtering.
4. **End-to-end verification pipeline benchmarks** — Full extraction/retrieval/windowing/relevance/NLI/guard/aggregation execution.

---

## 2. Separation of Model Profiles

Production defaults and historical real-benchmark configurations use **different** NLI models and experimental flags and must always be reported as separate profiles:

| Profile ID | NLI Model | Revision | Flags | Purpose |
|---|---|---|---|---|
| `real_v1_prod_default_minilm_fp32` | `cross-encoder/nli-MiniLM2-L6-H768` | `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` | `issuer_context=false`, `overlap_conflict_resolution=false`, no harness embed cache | Reflects unmodified production default behavior |
| `real_v1_ebench_deberta_fp32` | `Xenova/DeBERTa-v3-base-mnli-fever-anli` | `72a1ce83a0144efaf828b3c3844320a61197a53d` | `issuer_context=true`, `overlap_conflict_resolution=true`, harness exact-text embed cache | Comparable to historical `e2c_contradiction_guard_v2` evaluation |

Never compare two runs while silently changing both retrieval and NLI model configuration.

---

## 3. Mandatory Environment Manifest Fields

Every baseline or experiment run must write a machine-readable manifest (see [m1_baseline_manifest.json](m1_baseline_manifest.json)) recording:

- Repository, branch, full 40-character Git commit SHA, `working_tree_dirty` flag, and `tracked_diff_sha256` (whenever dirty).
- Protected `backend/app/services/pdf_extractor.py` SHA-256 (`67d978c1a87e3654d2b9ff06d1149fc304dd7443fedcdeb70fb227aefc3dcfeb`).
- Dataset ID, version, frozen date, manifest SHA-256, dataset SHA-256, claims/annotations/gold-evidence file SHA-256, claim count, and class distribution.
- NLI model ID, revision, ONNX filename, ONNX SHA-256, companion file SHA-256 hashes, label map, precision, execution provider, `max_length`, `batch_size`, `num_threads`, `max_pairs`.
- Retrieval configuration (`chunk_size`, `chunk_overlap`, `retrieval_top_k`, `hybrid_search_enabled`, `hybrid_rrf_k`, `hybrid_candidate_limit`, Ollama model name/digest/dimensions).
- Relevance configuration (`window_strategy`, `min_anchor_coverage`, `min_matched_anchors`, `issuer_context_enabled`).
- Policy profile and thresholds (`experimental_m1_6`: `E>=0.80`, `C>=0.75`, `conflict>=0.60`, `decisive>=0.50`, `min_supporting_sources=1`), guard flags, and overlap-resolution flag.
- Python version, OS platform, CPU model/core counts, RAM, and pinned key dependency versions.
- Isolated Qdrant scratch path, collection name, distance metric, chunk counts, document hashes, and explicit confirmation that production Qdrant/SQLite were untouched.
- Repetition count, cold-start capture flag, and warm-up count.

---

## 4. Mandatory Metrics and Exact Denominators

### Classification (`n = 32` total, `24` verifiable, `16` SUPPORTED, `8` CONTRADICTED, `8` INSUFFICIENT_EVIDENCE)
- Confusion matrix (`3x3`), Accuracy (`correct / 32`), Macro-F1 (unweighted 3-class mean), per-class P/R/F1.
- False `SUPPORTED` count and rate (`FP_S / 16`).
- False `CONTRADICTED` count and rate (`FP_C / 24`).
- Correct abstentions (`TP_I / 8`) and incorrect abstentions (`(FN_S + FN_C) / 24`, also split by class).
- Overall coverage (`decisive / 32`), verifiable coverage (`verifiable_non_abstained / 24`), and selective accuracy (`decisive_correct / decisive`).

### Retrieval (`n = 24` verifiable claims with gold evidence)
- Hybrid `Recall@1`, `Recall@3`, `Recall@5`, `Recall@10`, `MRR@5`, `MRR@10`, `Precision@5`.
- Dense-only full-pool contribution (`Recall@1/3/5/10`, `MRR@5/10`, rank distribution).
- BM25-only full-pool contribution (`Recall@1/3/5/10`, `MRR@5/10`, rank distribution).
- Top-5 modality overlap (`both`, `dense_only`, `bm25_only`, `neither`).
- Source-isolation verification across all retrieved passages and windows.

### Relevance Filtering (always distinguish the two irrelevant-window denominators)
- Gold candidate windows, gold retained windows, gold rejected windows, window-level gold retention rate (`gold_kept / gold_cand`).
- Claim-level conditional gold retention (`claims_with_gold_kept / claims_with_gold_retrieved_top5`) and end-to-end (`claims_with_gold_kept / 24`).
- Irrelevant candidate windows, irrelevant retained windows, **irrelevant acceptance rate** (`irrel_kept / irrel_cand`), and **irrelevant share among retained NLI windows** (`irrel_kept / total_kept`).

### Performance
- Report **pipeline wall time** strictly separate from **evaluation harness diagnostic overhead** and **non-pipeline overhead**.
- Decompose retrieval into: `embedding_http`, `vector_search`, `qdrant_source_scroll`, `bm25_indexing`, `bm25_scoring`, and `rrf_fusion`.
- Report `windowing`, `relevance_filtering`, `nli_primary`, `nli_overlap_resolution`, `verdict_aggregation`, and `guards_and_pipeline_bookkeeping`.
- Always report `sum`, `mean`, `p50`, `p95`, `min`, `max`, `stdev`, cold-start timings, peak RSS memory, operation counts, and unique NLI windows per claim.

---

## 5. Publication & Privacy Rules

- Commit **only** safe aggregate metrics, hashes, environment metadata, and analysis summaries under `docs/evaluation/`.
- **Never** commit source PDFs, private claims, raw annotations, evidence excerpts, per-claim predictions, model weights, SQLite databases, `.env` files, or Qdrant runtime data.
- Never overwrite protected benchmark directories (`baseline`, `table_windows_v1`, `c1_zero_df_entity_clamp_v1`, `retrieval_fullpool_v1`).
