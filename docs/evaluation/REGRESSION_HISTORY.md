# VeriDoc Regression History

Chronological record of evaluated changes to VeriDoc's verification quality. Every entry uses verified JSON outputs and discloses denominators, percentage-point (`pp`) deltas, and regressions.

---

## Change `CHG-001`: Same-Window Deterministic Arithmetic Precedence (`VD-F001`)

- **Date:** 2026-12-27
- **Base Commit SHA:** `b8d18475539deaa3773f36be373e62492baaa887` (`baseline-b8d1847`; committed as `dc5c181`)
- **Dataset Version:** `benchmark_claims.json` (`N = 60`, SHA-256 `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`)
- **Baseline Configuration:** `experimental_m1_6` (`E>=0.80`, `C>=0.75`, `conflict>=0.60`, `decisive>=0.50`, `min_supporting_sources=1`), `cross-encoder/nli-MiniLM2-L6-H768` (ONNX), `nomic-embed-text` + Qdrant (`top_k=5`)
- **Modified Component:** `backend/app/services/verification_pipeline.py` (`_combine_with_arithmetic`, [lines 249–302](../../backend/app/services/verification_pipeline.py#L249-L302) and [658–664](../../backend/app/services/verification_pipeline.py#L658-L664))
- **Expected Benefit:** Resolve provable same-window arithmetic contradictions suppressed by NLI entailment hallucinations without degrading multi-window conflict safety or false-support rate.
- **Decision Document:** [ADR-007](../architecture/decisions/ADR-007-arithmetic-precedence.md)
- **Failure Reference:** [VD-F001](../engineering/FAILURE_ANALYSIS.md#vd-f001-arithmetic-contradiction-overridden-by-nli-entailment)
- **Source Outputs (local):** `benchmarks/results/2026-12-27_debugging_sprint/baseline_summary.json` and `after_fix_summary.json`

### Before / After Comparison (`N = 60`)

| Metric | Before (`b8d1847`) | After Fix | Difference |
|---|---:|---:|---:|
| Accuracy | 46.7% (`28/60`) | 48.3% (`29/60`) | **+1.7 pp** (`+1 claim`; +3.6% rel.) |
| Macro-F1 | 44.6% (`0.4461`) | 46.5% (`0.4647`) | **+1.9 pp** (+4.2% rel.) |
| Supported precision | 100.0% (`5/5`) | 100.0% (`5/5`) | 0.0 pp |
| Supported recall | 23.8% (`5/21`) | 23.8% (`5/21`) | 0.0 pp |
| Contradicted precision | 63.6% (`7/11`) | 66.7% (`8/12`) | **+3.0 pp** |
| Contradicted recall | 33.3% (`7/21`) | 38.1% (`8/21`) | **+4.8 pp** (`+1 claim`) |
| Correct abstention | 88.9% (`16/18`) | 88.9% (`16/18`) | 0.0 pp |
| False-supported rate | 0.0% (`0/39`) | 0.0% (`0/39`) | 0.0 pp |
| False-contradicted rate | 10.3% (`4/39`) | 10.3% (`4/39`) | 0.0 pp |
| Mean latency | 2,660.6 ms | 2,627.1 ms | -33.5 ms (-1.3% rel.) |
| P95 latency | 3,261.8 ms | 4,608.6 ms | **+1,346.8 ms (+41.3% rel.)** |
| Peak RSS memory | N/A | 637.14 MiB | Measured in `after_fix` only |

> **Denominator note:** Accuracy is over `60` claims (`+1.67 pp` rounded to `+1.7 pp`). FSR and FCR are over `39` non-positive claims (`21` + `18`). Correct abstention is over `18` `INSUFFICIENT_EVIDENCE` claims. Differences in percentage points (`pp`) are computed from the unrounded JSON values (`0.4833 - 0.4667 = +0.0166 ≈ +1.7 pp`; `0.4647 - 0.4461 = +0.0186 ≈ +1.9 pp`).

### Regression Analysis

- **Claims fixed:** `SB-C4` (`INSUFFICIENT_EVIDENCE` → `CONTRADICTED`).
- **Claims newly broken:** **0** (confirmed in `SPRINT_REPORT.md` §6 via 60-claim diff).
- **Latency regression observed:** P95 latency increased from `3,261.8 ms` to `4,608.6 ms` (`+1,346.8 ms`), even though `_combine_with_arithmetic` performs only a small set check over window observations. This is flagged as a measured regression/variance anomaly (likely local CPU/Ollama jitter in a single run, `N = 60`), not dismissed without repeated timing runs.
- **Test results:** `44/44` targeted tests passed on 2026-12-27 (`5` new in [test_arithmetic_precedence.py](../../backend/tests/test_arithmetic_precedence.py) + `39` existing in `backend/tests/test_verification_pipeline.py`).
- **Statistical & scope caveat:** This is a **small improvement (+1 claim)** on the existing 60-claim synthetic diagnostic benchmark. It does **not** establish real-world reliability or fix the dominant failure buckets (NLI: 13, relevance/tables: 6, dense retrieval: 4).
- **Final decision:** **Adopted** (committed independently at `dc5c181`).

---

## Change `CHG-002`: IDF-Weighted Anchor Coverage & Strict-Subset Window Focusing (`VD-F002`)

- **Date:** 2026-12-27
- **Commit SHA:** `6b5d790` (over `dc5c181`)
- **Dataset Version:** `benchmark_claims.json` (`N = 60`, SHA-256 `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`)
- **Modified Component:** `backend/app/services/claim_relevance.py` (`_assess`, `_focus_window`)
- **Expected Benefit:** Eliminate false-positive admission of unrelated windows caused by document-common entity/year tokens below the 50% ubiquity cliff (`VM-S3`) and drop unrelated neighbouring sentences that share only a strict subset of anchors (`SB-S3`).
- **Failure Reference:** [VD-F002](../engineering/FAILURE_ANALYSIS.md#vd-f002-relevant-evidence-rejected-by-relevance-filtering), [VD-F004](../engineering/FAILURE_ANALYSIS.md#vd-f004-incorrect-contradiction-predictions)
- **Source Outputs (local):** `benchmarks/results/v1_experiments/vdf002_relevance/vdf002_relevance_summary.json`

### Before / After Comparison (`N = 60`, vs. `CHG-001` / `after_fix`)

| Metric | `CHG-001` (`dc5c181`) | `CHG-002` (`6b5d790`) | Difference |
|---|---:|---:|---:|
| Accuracy | 48.3% (`29/60`) | 48.3% (`29/60`) | 0.0 pp |
| Macro-F1 | 46.5% (`0.4647`) | **47.0%** (`0.4696`) | **+0.5 pp** |
| `CONTRADICTED` precision | 66.7% (`8/12`) | **80.0%** (`8/10`) | **+13.3 pp** |
| `CONTRADICTED` F1 | 48.5% (`0.4848`) | **51.6%** (`0.5161`) | **+3.1 pp** |
| False-supported rate | 0.0% (`0/39`) | 0.0% (`0/39`) | 0.0 pp |
| False-contradicted rate | 10.3% (`4/39`) | **5.1%** (`2/39`) | **-5.1 pp (-50% rel.)** |
| Correct abstention | 88.9% (`16/18`) | 88.9% (`16/18`) | 0.0 pp |
| Kept windows sent to NLI | 92 | **52** | **-40 (-43.5%)** |
| Irrelevant kept windows | 30/92 (32.6%) | **4/52 (7.7%)** | **-24.9 pp (-86.7% count)** |
| Expected page in kept NLI | 39/51 (76.5%) | 37/51 (72.5%) | -2 (both irrelevant: `KR-I3`, `SB-P2` HPLC) |
| Mean / P95 latency | 2,627.1 / 4,608.6 ms | **2,495.5 / 2,891.0 ms** | **-131.6 / -1,717.6 ms** |

- **False contradictions eliminated:** `VM-S3` and `SB-S3` (`SUPPORTED → CONTRADICTED` errors dropped from `2/21` to **`0/21`**).
- **Test results:** `63/63` targeted tests passed (`test_claim_relevance.py`, `test_evidence_windowing.py`, `test_verification_pipeline.py`, `test_arithmetic_precedence.py`).
- **Final decision:** **Adopted** (committed at `6b5d790`).

---

## Change `CHG-003`: Hybrid BM25 + Dense Reciprocal Rank Fusion (`VD-F003`)

- **Date:** 2026-12-27
- **Commit SHA:** `a756697` (over `6b5d790`)
- **Modified Components:** `backend/app/core/config.py`, `backend/app/services/bm25.py`, `backend/app/services/vector_store.py` (`list_source_passages`), `backend/app/services/evidence_retrieval.py`
- **Source Outputs (local):** `benchmarks/results/v1_experiments/vdf003_retrieval/retrieval_matrix.json`, `benchmarks/results/v1_experiments/vdf003_hybrid_rrf/vdf003_hybrid_rrf_summary.json`

### Retrieval Experiment Matrix (`n = 32` target-chunk claims)

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR | Mean Retrieval Latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense-only | 59.4% (`19/32`) | 75.0% (`24/32`) | 78.1% (`25/32`) | 87.5% (`28/32`) | 0.6833 | 2,187.2 ms |
| BM25-only | 78.1% (`25/32`) | 90.6% (`29/32`) | 90.6% (`29/32`) | 90.6% (`29/32`) | 0.8385 | 0.151 ms |
| Union (interleaved) | 59.4% (`19/32`) | 84.4% (`27/32`) | 87.5% (`28/32`) | 90.6% (`29/32`) | 0.7318 | — |
| **Dense+BM25 RRF (`10, k=60`)** | **65.6% (`21/32`)** | **87.5% (`28/32`)** | **87.5% (`28/32`)** | **90.6% (`29/32`)** | **0.7483** | 2,187.4 ms |

### End-to-End Impact (`N = 60`, vs. `CHG-002`)

- **Expected page in kept NLI:** `37/51 (72.5%)` → **`39/51 (76.5%)`** (`+2` target pages recovered).
- **Target chunks newly reaching NLI:** `VM-S4` (Board share repurchase) and `VM-C3` (`"no additional acquisitions"`) — both returned `NEUTRAL_ONLY` (`N=0.985`, `N=0.909`) from `MiniLM2-L6-H768`, proving the remaining bottleneck is NLI capability rather than retrieval.
- **Safety metrics:** Unchanged (`FSR = 0.0%`, `FCR = 5.1%`, `Correct Abstention = 88.9%`).
- **Irrelevant kept windows:** `6/58 (10.3%)` (still `-68.3%` below baseline `32.6%`).
- **Latency:** `2,548.4 ms` mean / `2,886.1 ms` P95.
- **Test results:** `22/22` passed (`test_evidence_retrieval.py`, `test_vector_store.py`), including explicit document-isolation verification.
- **Final decision:** **Adopted** (committed at `a756697`).

---

## Change `CHG-004`: Conservative Antecedent Resolution in Compound Claims (`VD-F005`)

- **Date:** 2026-12-27
- **Commit SHA:** `bd584d6` (over `a756697`)
- **Modified Component:** `backend/app/services/claim_decomposer.py`
- **Source Outputs (local):** `benchmarks/results/v1_experiments/vdf005_compound/vdf005_compound_summary.json`

### End-to-End Impact (`N = 60`, vs. `CHG-003`)

- **Compound decomposition success:** **`1/6 (16.7%)` → `4/6 (66.7%)`** (`+50.0 pp`, 4× improvement; `KR-P1`, `KR-P2`, `VM-P2` now split cleanly with unambiguous antecedent resolution alongside `SB-P2`).
- **Sub-claim verification improvements:** `KR-P1[A0]` (`E=0.973`) and `SB-P2[A0]` (`E=0.978`) now verify as `SUPPORTED`, while compound aggregation stays conservatively `INSUFFICIENT_EVIDENCE` whenever sibling sub-claims lack decisive evidence.
- **Safety metrics:** Unchanged (`FSR = 0.0%`, `FCR = 5.1%`, `Correct Abstention = 88.9%`).
- **Latency note:** Overall P95 moved to `4,850.9 ms` **solely because** 4 compound claims now execute 2 sequential atomic claim verifications (~2.4s each); warm single-subclaim P95 remained `2,859.2 ms` (`n = 55`).
- **Test results:** `101/101` passed (`test_claim_decomposer.py`, `test_verdict_aggregation.py`); full backend suite **`662 passed, 8 skipped, 0 failed`**.
- **Final decision:** **Adopted** (committed at `bd584d6`).

---

## Latency Variance Investigation (Section 11)

Warm single-subclaim latency (`excluding cold-start KR-S1 and 2-subclaim decomposed claims`) across all 5 runs:

| Run | Overall Mean | Warm 1-Subclaim Mean | Warm 1-Subclaim P95 | Top-4 Outliers |
|---|---:|---:|---:|---|
| Baseline (`b8d1847`) | 2,660.6 ms | 2,431.1 ms | 2,916.2 ms (`n=58`) | `KR-S1=13115`, `SB-P2=5516`, `SB-C2=3714`, `VM-P2=3238` |
| `CHG-001` (`VD-F001`) | 2,627.1 ms | 2,508.8 ms | 3,526.1 ms (`n=58`) | `KR-S1=6088`, `SB-P2=6026`, `SB-C2=4827`, `SB-S4=4597` |
| `CHG-002` (`VD-F002`) | 2,495.5 ms | 2,422.6 ms | **2,819.4 ms** (`n=58`) | `KR-S1=4770`, `SB-P2=4452`, `KR-S5=3021`, `SB-S3=2884` |
| `CHG-003` (`VD-F003`) | 2,548.4 ms | 2,468.8 ms | **2,826.9 ms** (`n=58`) | `KR-S1=5007`, `SB-P2=4701`, `KR-S5=3061`, `SB-S3=2877` |
| `CHG-004` (`VD-F005`) | 2,678.7 ms | 2,465.8 ms | **2,859.2 ms** (`n=55`) | `KR-P1=5774`, `KR-S1=4912`, `VM-P2=4887`, `SB-P2=4849` |

**Conclusion:** The `CHG-001` P95 spike (`3,261.8 → 4,608.6 ms`) was runtime/Ollama variance plus cold-start (`KR-S1`), **not** arithmetic precedence overhead. All three subsequent V1 fixes improved warm single-subclaim P95 relative to baseline (`2,916.2 ms → 2,819–2,859 ms`).

---

## Pre-Existing Model-Level NLI Benchmark (`nli_model_comparison_v2.json`)

| Model | ONNX Size | `veridoc_synth_cal_180` Acc / Macro-F1 / FSR / ECE | `scifact_dev_180` Acc / Macro-F1 / FSR / FCR |
|---|---:|---:|---:|
| `minilm_l6_fp32` (current default) | 313.4 MB | 78.3% / 78.1% / 1.7% / 0.127 | 50.0% / 48.4% / 0.8% / 10.8% |
| `deberta_v3_small_fp32` | 541.7 MB | 68.3% / 65.9% / 1.7% / 0.266 | 56.1% / 54.8% / 2.5% / 9.2% |
| `deberta_v3_base_mfa_int8` | 233.0 MB | 99.4% / 99.4% / 0.8% / 0.063 | 57.8% / 57.5% / **23.3%** / 12.5% |
| **`deberta_v3_base_mfa_fp32`** | 704.4 MB | **93.3% / 93.1% / 0.0% / 0.020** | **63.9% / 63.5% / 3.3% / 5.0%** |
| `mminilm_v2_xnli_fp32` | 408.3 MB | 71.1% / 71.1% / 6.7% / 0.058 | 47.8% / 46.5% / 3.3% / 12.5% |
| `distilbert_mnli_fp32` | 255.5 MB | 40.0% / 39.6% / 25.8% / 0.482 | 53.9% / 52.7% / 2.5% / 11.7% |

> **Recommendation:** `deberta_v3_base_mfa_fp32` (`Xenova/DeBERTa-v3-base-mnli-fever-anli`, already cached locally) is the clear next upgrade candidate. Do **not** adopt `int8` quantization without re-calibration due to its **23.3% FSR** on SciFact.
