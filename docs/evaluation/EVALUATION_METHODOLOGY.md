# VeriDoc Evaluation Methodology

**Status date:** 2026-12-27

This document defines how VeriDoc is evaluated and distinguishes **model-level** benchmarks from **end-to-end system** benchmarks.

---

## 1. Core Principles

- **Model-level NLI accuracy is not system accuracy.** An isolated cross-encoder score on clean sentence pairs does not capture PDF extraction noise, retrieval misses, windowing truncation, relevance gating, or verdict aggregation errors.
- **Retrieval success is not verification success.** Retrieving the expected page (or even exact chunk) does not guarantee the NLI model or aggregation policy outputs the right verdict.
- **Correct abstention is distinct from classification accuracy.** Returning `INSUFFICIENT_EVIDENCE` on an ungrounded claim is desirable (correct abstention), whereas returning it on a clearly supported or contradicted claim lowers recall.
- **HTTP 200 ≠ correct verdict.** Pipeline/API execution success (`60/60`) measures availability and error handling, not factual reliability.
- **Always disclose small denominators.** On a 60-claim diagnostic benchmark, a single claim shifts accuracy by `1.67` percentage points (`1/60`).

---

## 2. Current Diagnostic Dataset

- **Path:** `benchmarks/archives/2026-12-22_60claim_recovery/inputs/benchmark_claims.json` (local archive).
- **SHA-256:** `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`
- **Size:** `N = 60` synthetic claims across 3 fictional 6-page PDFs (`20` claims each):
  - **Kestrel Robotics** (fictional employee handbook)
  - **VerveMetrics Holdings Corp.** (fictional annual report)
  - **CascPET / Journal of Applied Biocatalysis** (fictional synthetic biology paper)
- **Class distribution (ground truth):**
  - `SUPPORTED`: 21 claims (`35.0%`)
  - `CONTRADICTED`: 21 claims (`35.0%`)
  - `INSUFFICIENT_EVIDENCE`: 18 claims (`30.0%`)
- **Sub-categories tracked:** Numerical/Table (`n = 6`), Compound/Paraphrased (`n = 6`).
- **Dataset versioning:** Claims are pinned by SHA-256 hash; historical archives are never overwritten.
- **Important limitation:** This is a **diagnostic synthetic benchmark**, not an independently annotated real-world test set. All 60 labels were validated against the 3 synthetic PDFs, but no separate train/dev/test split exists within these 60 claims.

---

## 3. Ground-Truth Label Definitions

| Label | Meaning |
|---|---|
| `SUPPORTED` | The claim is fully entailed by the provided source document(s), including valid arithmetic derived directly from document values. |
| `CONTRADICTED` | The claim is directly refuted by the provided source document(s), including mathematically false comparisons or negated policies/exceptions. |
| `INSUFFICIENT_EVIDENCE` | The provided document(s) do not contain enough information to prove or refute the claim (includes `insufficient_relevant` and `unrelated_absent` claims). |

---

## 4. Metrics Reported

### Classification Metrics
- **Accuracy:** `(TP_S + TP_C + TP_I) / N`
- **Macro-F1:** Unweighted mean of per-class F1 scores across `SUPPORTED`, `CONTRADICTED`, and `INSUFFICIENT_EVIDENCE`.
- **Per-class Precision, Recall, F1:** Always reported with numerator/denominator counts.

### Trustworthiness & Safety Metrics
- **False `SUPPORTED` Rate (FSR):** `(Count of non-SUPPORTED claims predicted SUPPORTED) / (Total non-SUPPORTED claims)`. Denominator on the 60-claim set = `39` (`21 C + 18 I`).
- **False `CONTRADICTED` Rate (FCR):** `(Count of non-CONTRADICTED claims predicted CONTRADICTED) / (Total non-CONTRADICTED claims)`. Denominator on the 60-claim set = `39` (`21 S + 18 I`).
- **Correct Abstention Rate:** `(TP_I) / (Total INSUFFICIENT_EVIDENCE claims)`. Denominator on the 60-claim set = `18`.

### Retrieval & Filtering Metrics
- **Expected Page in Candidates:** Fraction of claims with a ground-truth page (`n = 51`) where that page appears in retrieved passages. *(Note: can mask chunk-level misses; see `VD-F003`.)*
- **Expected Page Retained After Relevance Gate:** Fraction of claims (`n = 51`) where the expected page survives relevance filtering and reaches NLI.
- **Irrelevant Kept Windows Rate:** Fraction of windows reaching NLI that do not belong to the claim's expected page.
- **Chunk-Level Recall@5:** Verified separately via `check_retrieval_recall.py` by checking distinctive substrings in Qdrant payloads.

### Calibration Metrics
- Not yet systematically computed on the 60-claim end-to-end benchmark (`N = 60` is small for ECE/Brier binning). Planned once larger held-out evaluation sets are integrated.

### Latency & Memory Metrics
- **Total Latency (mean / median / p95):** End-to-end pipeline time per claim (retrieval + relevance + NLI + aggregation).
- **Stage Breakdown:** Mean ms spent in retrieval, relevance gating, and NLI inference.
- **Memory (RSS):** Process resident set size before load, after load, after run, and peak RSS (captured starting in the 2026-12-27 `after_fix` run).

---

## 5. Runtime Configuration & Reproducibility

For the 2026-12-27 debugging sprint runs:
- **Git base SHA:** `b8d18475539deaa3773f36be373e62492baaa887` (`baseline-b8d1847`)
- **Policy profile:** `experimental_m1_6` (`min_decisive_probability=0.50`, `min_entailment_probability=0.80`, `min_contradiction_probability=0.75`, `min_conflict_probability=0.60`, `min_supporting_sources=1`)
- **NLI model:** `cross-encoder/nli-MiniLM2-L6-H768` (ONNX CPU float32, rev `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`, SHA-256 `807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3`)
- **Embedding / Vector Store:** Ollama `nomic-embed-text` + local Qdrant (`top_k=5`, `chunk_size=800`, `chunk_overlap=120`)

Every run writes immutable JSON metadata (`git_sha`, `dataset_sha256`, `policy_thresholds`, `models`, `latency_ms`, `memory_mb`) alongside per-claim predictions so incompatible runs are never silently compared.

---

## 6. Dataset Separation & Future Evaluation

To claim real-world reliability, VeriDoc requires:
1. Freezing any threshold/policy tuning against a **dev/calibration** split.
2. Reporting final quality only on a **held-out, independently annotated** test split of real documents (tables, footnotes, multi-page policies, OCR/scanned PDFs).
3. Separating public dataset adapters (e.g., ANLI, MultiNLI, RAGTruth) from user-document PDF benchmarks.

See [benchmarks/M1_3_EVALUATION_AND_DATASETS.md](../../benchmarks/M1_3_EVALUATION_AND_DATASETS.md) and [benchmarks/VERIDOC_ANNOTATION_GUIDE.md](../../benchmarks/VERIDOC_ANNOTATION_GUIDE.md) for dataset-acquisition and annotation details.
