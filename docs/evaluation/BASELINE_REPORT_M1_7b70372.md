# VeriDoc Reproducible Baseline Report (Milestone 1 — `7b70372`)

- **Baseline Git SHA:** `7b703723c96a733d2cf5a03eb4bef86844485c4f` (`main`, **clean working tree**, `tracked_diff_sha256: null`)
- **Protected `pdf_extractor.py` SHA-256:** `67d978c1a87e3654d2b9ff06d1149fc304dd7443fedcdeb70fb227aefc3dcfeb` (verified unchanged)
- **Dataset:** `vm_p1_relevance_real_v1` (`v1.0.0`, frozen `2026-12-27`, manifest SHA-256 `59cb56b9a926df5657f010c060647e63ffccdf389283995b5f77c3dc73678b99`, dataset SHA-256 `6c1130ab507ef4abafef29b085c03a0bf03a43bf8d7281906cc9676f931c0c4e`)
- **Corpus:** 4 SEC EDGAR Form ARS / Form 10-K PDFs (`504` total pages, `3,294` chunks in isolated scratch Qdrant copy `veridoc_real_v1_chunks`, Cosine, `nomic-embed-text` 768-dim)
- **Claims:** `32` (`SUPPORTED=16`, `CONTRADICTED=8`, `INSUFFICIENT_EVIDENCE=8`). **Single annotator** (two blind raw-PDF passes); no multi-annotator Cohen's kappa claimed.
- **Machine-readable artifacts:** [m1_baseline_metrics.json](m1_baseline_metrics.json) and [m1_baseline_manifest.json](m1_baseline_manifest.json)
- **Protocol:** [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md)
- **Hardware / runtime:** Windows 11, Python `3.11.9`, 13th Gen Intel Core i5-13420H (8 physical / 12 logical cores), `15.67 GiB` RAM, ONNX Runtime `1.32.0` (`CPUExecutionProvider`, 4 threads), Qdrant client `1.20.0`, Ollama `nomic-embed-text:latest` (`0a109f42...`, F16, 137M params).

> **Note:** All figures in this report are from the **32-claim real SEC benchmark (`vm_p1_relevance_real_v1`)** and are strictly separate from the 60-claim synthetic benchmark documented in [BASELINE_REPORT.md](BASELINE_REPORT.md). Because `n = 32` is small and single-annotated, one claim moves accuracy by `3.125 pp`.

---

## 1. Classification Quality (`n = 32`)

| Metric | Historical `e2c_contradiction_guard_v2` (`7bd831e`, DeBERTa)* | Clean HEAD `real_v1_ebench_deberta_fp32` (`7b70372`, DeBERTa) | Clean HEAD `real_v1_prod_default_minilm_fp32` (`7b70372`, MiniLM) |
|---|---:|---:|---:|
| Accuracy | 53.12% (`17/32`) | **53.12% (`17/32`)** | **40.62% (`13/32`)** |
| Macro-F1 | 53.57% | **52.63%** | **39.10%** |
| Macro Precision / Recall | 78.26% / 58.33% | 70.45% / 58.33% | 76.54% / 47.92% |
| `SUPPORTED` P / R / F1 (`n=16`) | 100.0% / 37.5% / 54.55% | 100.0% / 37.5% / 54.55% | 100.0% / 18.75% / 31.58% |
| `CONTRADICTED` P / R / F1 (`n=8`) | 100.0% / 37.5% / 54.55% | 75.0% / 37.5% / 50.00% | 100.0% / 25.0% / 40.00% |
| `INSUFFICIENT_EVIDENCE` P / R / F1 (`n=8`) | 34.78% / 100.0% / 51.61% | 36.36% / 100.0% / 53.33% | 29.63% / 100.0% / 45.71% |
| False `SUPPORTED` (`denom=16`) | 0 (0.00%) | **0 (0.00%)** | **0 (0.00%)** |
| False `CONTRADICTED` (`denom=24`) | 0 (0.00%) | **1 (4.17%)** | **0 (0.00%)** |
| Correct abstentions (`denom=8`) | 8/8 (100.0%) | **8/8 (100.0%)** | **8/8 (100.0%)** |
| Incorrect abstentions (`denom=24`) | 15/24 (62.50%) | **14/24 (58.33%)** (`9 S`, `5 C`) | **19/24 (79.17%)** (`13 S`, `6 C`) |
| Overall coverage (`decisive / 32`) | 9/32 (28.12%) | 10/32 (31.25%) | 5/32 (15.62%) |
| Verifiable coverage (`denom=24`) | 9/24 (37.50%) | 10/24 (41.67%) | 5/24 (20.83%) |
| Selective accuracy (`correct / decisive`) | 9/9 (100.0%) | 9/10 (90.00%) | 5/5 (100.0%) |

*\*Historical `e2c_contradiction_guard_v2` was recorded at `7bd831e` before commit `4f8093f` enabled source-aware issuer normalization inside `VerificationPipelineService` when `source_context_map` is supplied.*

### Confusion Matrices (Rows = Expected, Columns = Actual)

**`real_v1_ebench_deberta_fp32` (`7b70372`):**

| Expected \ Actual | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| `SUPPORTED` | 6 | 1 | 9 | 16 |
| `CONTRADICTED` | 0 | 3 | 5 | 8 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 8 | 8 |

**`real_v1_prod_default_minilm_fp32` (`7b70372`):**

| Expected \ Actual | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| `SUPPORTED` | 3 | 0 | 13 | 16 |
| `CONTRADICTED` | 0 | 2 | 6 | 8 |
| `INSUFFICIENT_EVIDENCE` | 0 | 0 | 8 | 8 |

### Critical Regression Finding vs. Historical `e2c_contradiction_guard_v2`

Comparing `real_v1_ebench_deberta_fp32` (`7b70372`) against historical `e2c_contradiction_guard_v2` (`7bd831e`):
- **Top-5 retrieval parity:** `32/32` (`100.0%` exact chunk-list match).
- **Verdict parity:** `31/32` (`1` regression).
- **Single changed claim (`RW-FTNT-01`):** `INSUFFICIENT_EVIDENCE` (`WEAK_CONTRADICTION_ONLY`, 2 kept windows on pages 68–69) → **`CONTRADICTED`** (`CONTRADICTED_BY_EVIDENCE`, 7 kept windows including a non-gold window on **page 8** labeled decisive contradiction).
- **Root cause:** Commit `4f8093f` wired `source_issuer` normalization into `assess_windows()` whenever `source_context_map` is passed to `VerificationPipelineService`. Stripping issuer tokens lowered the anchor-coverage denominator, which raised gold window retention (`15/32 → 21/27`) **but nearly tripled irrelevant retained windows** (`22 → 60`) and introduced `1` false `CONTRADICTED` verdict (`0/24 → 1/24`). This directly motivates Milestone 5 (claim-aware relevance filtering) before enabling issuer normalization by default.

---

## 2. Retrieval Quality (`n = 24` Verifiable Claims)

Identical across both model profiles (`32/32` source-isolated, `all_documents_isolated = true`).

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@5 | MRR@10 | Precision@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-only (full pool) | 16.67% (`4/24`) | 37.50% (`9/24`) | 58.33% (`14/24`) | 70.83% (`17/24`) | 0.3000 | 0.3164 | — |
| **BM25-only (full pool)** | **58.33% (`14/24`)** | **79.17% (`19/24`)** | **83.33% (`20/24`)** | **87.50% (`21/24`)** | **0.6979** | **0.7031** | — |
| Hybrid RRF (`k=60`, `cand=10`) | 37.50% (`9/24`) | 66.67% (`16/24`) | 79.17% (`19/24`) | 83.33% (`20/24`) | 0.5458 | 0.5528 | 0.1833 |

**Top-5 modality overlap (`n = 24`):**
- Both Dense and BM25 in top-5: **`14`**
- BM25 uniquely in top-5: **`6`**
- Dense uniquely in top-5: **`0`**
- Neither in top-5: **`4`**

---

## 3. Relevance Filtering Quality (`n = 32` Claims)

| Metric (exact denominator shown) | Historical `e2c_v2` (`7bd831e`) | Clean HEAD DeBERTa (`7b70372`, issuer norm ON) | Clean HEAD MiniLM (`7b70372`, issuer norm OFF) |
|---|---:|---:|---:|
| Total candidate windows | 732 | 717 | 728 |
| Total retained windows | 37 (5.05%) | 81 (11.30%) | 50 (6.87%) |
| Gold candidate / retained / rejected | 32 / 15 / 17 | 27 / 21 / 6 | 31 / 16 / 15 |
| Window-level gold retention (`kept / cand`) | 46.88% (`15/32`) | **77.78% (`21/27`)** | 51.61% (`16/31`) |
| Claim-level conditional gold retention | 66.67% (`12/18`) | **88.89% (`16/18`)** | 72.22% (`13/18`) |
| Claim-level end-to-end gold retention (`denom=24`) | 50.00% (`12/24`) | **66.67% (`16/24`)** | 54.17% (`13/24`) |
| Irrelevant candidate / retained | 700 / 22 | 690 / 60 | 697 / 34 |
| **Irrelevant acceptance rate** (`irrel_kept / irrel_cand`) | **3.14% (`22/700`)** | 8.70% (`60/690`) | 4.88% (`34/697`) |
| **Irrelevant share of kept NLI windows** (`irrel_kept / total_kept`) | **59.46% (`22/37`)** | 74.07% (`60/81`) | 68.00% (`34/50`) |

---

## 4. Performance & Memory Summary (Single Run, `n = 32` Claims)

> **System stall disclosure:** During this single-repetition Milestone 1 run, each profile experienced one rare ~2.5-minute Ollama HTTP stall (`153.1s` in DeBERTa, `164.3s` in MiniLM) and the MiniLM harness diagnostic loop experienced one `590.7s` Qdrant search pause. Those anomalies distort `sum`/`mean`/`p95` and are flagged explicitly. Formal multi-repetition warm/cold profiling is performed in **Milestone 2**.

| Measurement | Historical `e2c_v2` (`7bd831e`) | Clean HEAD DeBERTa (`7b70372`) | Clean HEAD MiniLM (`7b70372`) |
|---|---:|---:|---:|
| Total benchmark wall time | 314.22 s | 838.37 s *(includes stall)* | 1,305.54 s *(includes stalls)* |
| Pipeline wall time sum (32 claims) | 154.60 s | 265.62 s *(warm 31 claims: 110.94 s)* | 258.30 s *(warm 31 claims: 93.49 s)* |
| Harness preload time | — | 5.39 s | 1.71 s |
| Harness per-claim diagnostics sum | — | 34.72 s (p50 `1,102.54 ms`) | 1,043.40 s (p50 `8,316.90 ms`) |
| Pipeline `p50` / `p95` | — | `3,138.41` / `8,322.62 ms` | `2,972.59` / `3,410.48 ms` |
| Retrieval `p50` | — | **`2,901.37 ms`** | **`2,908.51 ms`** |
| — Ollama embedding HTTP `p50` | — | `2,353.44 ms` | `2,345.92 ms` |
| — Qdrant source scroll `p50` | — | `328.64 ms` | `327.51 ms` |
| — BM25 index build `p50` | — | `122.20 ms` | `119.95 ms` |
| — Qdrant vector search `p50` | — | `87.50 ms` | `95.67 ms` |
| — BM25 scoring `p50` | — | `2.17 ms` | `1.98 ms` |
| — RRF fusion `p50` | — | `0.01 ms` | `0.01 ms` |
| Windowing `p50` | — | `1.62 ms` | `1.53 ms` |
| Relevance filtering `p50` | — | `4.57 ms` | `3.40 ms` |
| NLI primary `p50` / `p95` | — | `255.99` / `1,488.94 ms` | `41.51` / `359.94 ms` |
| Verdict aggregation + guards `p50` | — | `0.76 ms` | `0.59 ms` |
| Cold NLI model load | — | `2,684.20 ms` | `749.78 ms` |
| Peak RSS memory | `1,279.29 MiB` | **`1,296.30 MiB`** | **`714.27 MiB`** |
| Unique NLI windows / claim (mean / p50 / max) | `1.16` | `2.53` / `2.0` / `10` (`81` total) | `1.56` / `1.5` / `6` (`50` total) |
| Pipeline Qdrant scrolled chunks / BM25 builds | — | `26,352` / `32` | `26,352` / `32` |
| Harness diag scrolled chunks / BM25 builds | — | `52,704` / `64` | `52,704` / `64` |
| Harness Ollama HTTP requests | — | `0` (cached: 96 hits / 32 misses) | **`96`** (no cache; 3× extra calls!) |

### Key Takeaways Driving Milestone 2 & Later Milestones
1. **Steady-state hot path (DeBERTa p50 `3,138 ms`):** Ollama embedding HTTP (`75.0%`), Qdrant full-source scroll (`10.5%`), NLI inference (`8.2%`), BM25 index rebuild (`3.9%`), and Qdrant vector search (`2.8%`).
2. **Massive redundant work inside both pipeline and harness:** Every single claim re-scrolls the entire ~824-chunk document (`26,352` chunks/run) and rebuilds a brand-new `BM25Index` (`32` builds/run) inside `EvidenceRetrievalService.retrieve()`. The evaluation harness then scrolls the pool **twice more** (`52,704` chunks) and rebuilds BM25 **twice more** (`64` builds), plus makes **3× duplicate Ollama HTTP requests** when uncached.
3. **Issuer normalization trade-off (Milestone 5):** Passing `source_context_map` into `VerificationPipelineService` boosted gold window retention (`46.9% → 77.8%`) but exploded irrelevant NLI inputs (`22 → 60`) and introduced `1` false `CONTRADICTED` verdict (`RW-FTNT-01`, page 8).
4. **BM25 vs. Dense complementarity (Milestone 4/5):** On SEC financial filings, BM25-only `R@5` (`83.33%`) outperforms both Dense-only (`58.33%`) and Hybrid RRF (`79.17%`), with `6` claims uniquely recovered by BM25 and `0` uniquely recovered by Dense.
