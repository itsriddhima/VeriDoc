# VeriDoc Baseline Report (`b8d1847`)

**Run Date:** 2026-12-27  
**Base Commit:** `b8d18475539deaa3773f36be373e62492baaa887` (tag: `baseline-b8d1847`, unmodified)  
**Source of Truth:** `benchmarks/results/2026-12-27_debugging_sprint/baseline_summary.json` (local artifact)  
**Evaluation Policy:** `experimental_m1_6` (`E>=0.80`, `C>=0.75`, `conflict>=0.60`, `decisive>=0.50`, `min_supporting_sources=1`)

> This file preserves the **unmodified historical baseline** at `b8d1847`. It must never be edited to reflect later improvements. For the post-fix comparison, see [REGRESSION_HISTORY.md](REGRESSION_HISTORY.md).

---

## 1. Dataset Characteristics

- **Claims:** `N = 60` across 3 synthetic 6-page PDFs (`20` claims per document)
- **Dataset SHA-256:** `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`
- **Class distribution:** `SUPPORTED` = 21, `CONTRADICTED` = 21, `INSUFFICIENT_EVIDENCE` = 18
- **Pipeline execution:** `60/60` (`100.0%`) succeeded with `0` errors.

---

## 2. Consolidated Metrics (`N = 60`)

| Metric | Value | Fraction / Detail |
|---|---:|---|
| Accuracy | **46.7%** | `28/60` |
| Macro-F1 | **44.6%** | Unweighted 3-class mean |
| `SUPPORTED` P / R / F1 | 100.0% / 23.8% / 38.5% | TP=5, FP=0, FN=16 |
| `CONTRADICTED` P / R / F1 | 63.6% / 33.3% / 43.8% | TP=7, FP=4, FN=14 |
| `INSUFFICIENT_EVIDENCE` P / R / F1 | 36.4% / 88.9% / 51.6% | TP=16, FP=28, FN=2 |
| False `SUPPORTED` Rate | **0.0%** | `0/39` |
| False `CONTRADICTED` Rate | **10.3%** | `4/39` |
| Correct Abstention Rate | **88.9%** | `16/18` |
| Numerical / Table Accuracy | **16.7%** | `1/6` |
| Compound Decomposition Success | **16.7%** | `1/6` |

### Confusion Matrix (Rows = Expected, Columns = Actual)

| Expected \ Actual | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| **`SUPPORTED`** | 5 | 2 | 14 | 21 |
| **`CONTRADICTED`** | 0 | 7 | 14 | 21 |
| **`INSUFFICIENT_EVIDENCE`** | 0 | 2 | 16 | 18 |

---

## 3. Per-Document Breakdown (`n = 20` each)

| Document | Accuracy | Macro-F1 | FSR | FCR | Correct Abstention | Expected Page Kept | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Kestrel Robotics | 55.0% (`11/20`) | 53.9% | 0.0% (`0/13`) | 0.0% (`0/13`) | 100.0% (`6/6`) | 82.4% (`14/17`) | 2,979.4 ms |
| VerveMetrics | 35.0% (`7/20`) | 27.3% | 0.0% (`0/13`) | 15.4% (`2/13`) | 83.3% (`5/6`) | 70.6% (`12/17`) | 2,352.9 ms |
| SynBio (`CascPET`) | 50.0% (`10/20`) | 49.0% | 0.0% (`0/13`) | 15.4% (`2/13`) | 83.3% (`5/6`) | 76.5% (`13/17`) | 2,649.5 ms |

---

## 4. Retrieval, Latency, and Memory

- **Expected page in retrieved candidates:** `51/51` (`100.0%`) *(page-level; hides 4 chunk-level dense misses documented in [VD-F003](../engineering/FAILURE_ANALYSIS.md#vd-f003-dense-retrieval-misses-relevant-chunks))*.
- **Expected page retained after relevance gate:** `39/51` (`76.5%`).
- **Irrelevant kept windows reaching NLI:** `30/92` (`32.6%`).
- **Relevant-page rejected windows:** `332`.
- **Latency (total):** mean `2,660.6 ms` | median `2,369.4 ms` | p95 `3,261.8 ms`.
  - Stage means: retrieval `2,319.4 ms`, relevance `10.2 ms`, NLI `321.7 ms`.
- **Memory RSS:** Not captured in this baseline run (`null` in `baseline_summary.json`; measurement helper fixed before the `after_fix` run).

---

## 5. Representative Baseline Failures (`32` total)

| Earliest Pipeline Stage | Count | Examples | Failure ID |
|---|---:|---|---|
| Document extraction (flattened tables) | 2 | `VM-C1`, `VM-C5` | — (see [KNOWN_LIMITATIONS.md](../engineering/KNOWN_LIMITATIONS.md#1-document-extraction)) |
| Claim decomposition | 2 | `KR-P1`, `VM-P2` | [VD-F005](../engineering/FAILURE_ANALYSIS.md#vd-f005-compound-claim-verification-weaknesses) |
| Evidence retrieval (dense top-5 miss) | 4 | `VM-S4`, `VM-C3`, `VM-P1`, `KR-P2` | [VD-F003](../engineering/FAILURE_ANALYSIS.md#vd-f003-dense-retrieval-misses-relevant-chunks) |
| Decomposed sub-claim retrieval | 1 | `SB-P2` | [VD-F005](../engineering/FAILURE_ANALYSIS.md#vd-f005-compound-claim-verification-weaknesses) |
| Evidence windowing | 3 | `KR-S3`, `KR-S4`, `SB-S5` | — |
| Relevance filtering (dropped tables + false-positive windows) | 6 | `VM-S3`, `SB-S3`, `KR-N1`, `VM-N1`, `SB-N1`, `SB-N2` | [VD-F002](../engineering/FAILURE_ANALYSIS.md#vd-f002-relevant-evidence-rejected-by-relevance-filtering), [VD-F004](../engineering/FAILURE_ANALYSIS.md#vd-f004-incorrect-contradiction-predictions) |
| NLI inference (`MiniLM2-L6-H768`) | 13 | `KR-C1..C4`, `VM-S1/S2/S5`, `VM-I1`, `SB-S1/S2/C2/I3`, `VM-N2` | [VD-F004](../engineering/FAILURE_ANALYSIS.md#vd-f004-incorrect-contradiction-predictions) |
| Deterministic reasoning / Aggregation | 1 | `SB-C4` (`1.18 < 1.04` overridden by `E=0.956`) | [VD-F001](../engineering/FAILURE_ANALYSIS.md#vd-f001-arithmetic-contradiction-overridden-by-nli-entailment) |

*(Total = `2 + 2 + 4 + 1 + 3 + 6 + 13 + 1 = 32`.)*
