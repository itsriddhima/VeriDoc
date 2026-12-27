# VeriDoc Known Limitations

**Last reviewed:** 2026-12-27  
**Base commit:** `b8d18475539deaa3773f36be373e62492baaa887`

This document lists **verified** limitations observed in the codebase, tests, and benchmark artifacts. Hypothetical concerns not yet evaluated are explicitly labeled as not yet evaluated.

---

## 1. Document Extraction

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Flattened PDF tables lose column-year header binding in historical index | `VM-C1` (`64.4 65.6 61.1`), `VM-C5` (`60.0 85.0`) in `failures_trace.txt` | NLI cannot tell which value belongs to FY2025 vs. FY2024 | Uncommitted structure-aware table work exists in `pdf_extractor.py` (not yet indexed in Qdrant) | Re-index into a separate versioned Qdrant collection and benchmark | Partially mitigated *(unindexed)* |
| No OCR for scanned PDFs | No OCR integration in `backend/app/services/pdf_extractor.py` | Image-only PDFs yield empty/unusable text | Rejected/unextracted; documented in architecture | Evaluate local OCR (e.g., Tesseract) | Open |

## 2. Tables and Numerical Information

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Low numerical/table accuracy (`1/6`, `16.7%`) | `baseline_summary.json` & `after_fix_summary.json` | Fails on multi-row sums, ratios, and percentages (e.g., `VM-N1`, `VM-N2`, `SB-N1`, `SB-N2`) | Single-window inequality comparison via `claim_reasoning.py` + `ADR-007` | Multi-row table context + expanded deterministic arithmetic | Open |
| Percentage/ratio claims rely on NLI | `VM-N2` (`156.8 / 568.4 = 27.59%` vs. claimed `18.0%`) emitted `neutral = 0.941` | Numerical contradictions missed | None for ratios/percentages | Add deterministic ratio/percentage evaluation | Open |

## 3. Claim Decomposition

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Narrow comma-plus-"and" decomposition (`1/6` compound success) | `KR-P1`, `KR-P2`, `VM-P1`, `VM-P2` in `failures_trace.txt` ([VD-F005](FAILURE_ANALYSIS.md#vd-f005-compound-claim-verification-weaknesses)) | Multi-fact sentences hit `decomposition_limitation` and abstain | Conservative abstention prevents false `SUPPORTED` | Broader clause splitter + regression suite | Open |
| Sub-claim retrieval mismatch after decomposition | `SB-P2` `A0` retrieved pg 3 instead of pg 2 | Valid split still fails verification | None | Hybrid retrieval + per-sub-claim ranking | Open |

## 4. Retrieval

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Dense-only `top_k=5` misses exact lexical/numeric chunks | 4/32 baseline failures (`VM-S4` r6, `VM-C3` r7, `VM-P1` r11, `KR-P2` r10) where BM25 ranked #1–#3 ([VD-F003](FAILURE_ANALYSIS.md#vd-f003-dense-retrieval-misses-relevant-chunks)) | Target evidence never reaches NLI | Experimental `bm25.py` exists untracked (not integrated) | Controlled hybrid dense+BM25 RRF benchmark | Open |

## 5. Evidence Windowing

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| `window_2` + focusing can split qualifying context from target facts | `KR-S3`, `KR-S4`, `SB-S5` in `failures_trace.txt` | Missing eligibility/scope context produces `neutral` (`0.948–0.994`) | Overlapping sentence windows | Context-preserving section/paragraph expansion | Open |

## 6. NLI Model Limitations

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Small cross-encoder (`nli-MiniLM2-L6-H768`) is the largest failure bucket (13/32 baseline failures) | `failures_trace.txt`: `KR-C1..C4`, `VM-S1/S2/S5`, `VM-I1`, `SB-S1/S2/C2/I3`, `VM-N2` | Emits `neutral` on paraphrases/exceptions, under-confident scores below threshold, and false contradictions (`VM-I1` `C=0.957`, `SB-I3` `C=0.817`) | High decisive thresholds (`E>=0.80`, `C>=0.75`) limit false `SUPPORTED` (`0.0%`) | Head-to-head benchmark against FEVER/ANLI-trained NLI models | Open |
| Same-window arithmetic hallucination | `SB-C4`: MiniLM emitted `E=0.956` on `$1.18/kg` vs. `$1.04/kg` | Overrode deterministic proof prior to `ADR-007` | Same-window arithmetic precedence (`VD-F001`, uncommitted) | Replace/augment NLI with stronger model | Partially mitigated |

## 7. Verdict Aggregation

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Multi-window disagreements always abstain | Design choice in [ADR-007](../architecture/decisions/ADR-007-arithmetic-precedence.md) | Reduces recall when one window is noisy and another is valid | Safe abstention avoids silent override | Improve upstream relevance filtering first | Won't Fix *(safety trade-off)* |
| High abstention / low recall | `SUPPORTED` recall `23.8%` (`5/21`), `CONTRADICTED` recall `38.1%` (`8/21`) in `after_fix_summary.json` | System abstains on many verifiable claims | Preserves `0.0%` false `SUPPORTED` rate | Fix upstream NLI, relevance, and retrieval | Open |

## 8. Evaluation Dataset Limitations

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| Diagnostic synthetic benchmark only (`N = 60`, 3 fictional 6-page PDFs) | `benchmarks/archives/2026-12-22_60claim_recovery/` | Small denominators (each claim = `1.67 pp`); does **not** establish real-world reliability | Documented clearly in [EVALUATION_METHODOLOGY.md](../evaluation/EVALUATION_METHODOLOGY.md) | Build independently annotated, held-out real-document test split | Open |
| No train/dev/test separation for these 60 claims | `benchmark_reconstruction_report.md` §6 | Risk of overfitting thresholds/rules to the diagnostic set | Changes evaluated minimally and documented transparently | Lock held-out split before threshold tuning | Open |

## 9. Performance and Hardware

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| CPU-only latency (~2.6 s mean per claim; ~2.2–2.3 s in retrieval/embedding) | `baseline_summary.json` (`2,660.6 ms` mean, `3,261.8 ms` p95) & `after_fix_summary.json` (`2,627.1 ms` mean, `4,608.6 ms` p95) | Multi-claim documents take tens of seconds sequentially | Local ONNX runtime | Embedding batching/caching, reranking budget control | Open |
| Baseline RSS memory not captured | `baseline_summary.json` `memory_mb` fields are `null` (`after_fix` peak RSS: `637.14 MiB`) | Cannot compare before/after memory delta for `ADR-007` | Fixed ctypes helper prior to `after_fix` run | Always capture RSS in future runs | Partially mitigated |

## 10. Operational and Production Limitations

| Limitation | Evidence | Impact | Current Mitigation | Future Direction | Status |
|---|---|---|---|---|---|
| No authentication, authorization, or user/tenant isolation | Verified in `docs/architecture/system-architecture.md` and `backend/app/main.py` | Cannot safely expose API to untrusted multi-user traffic | Source-ID scoping only (not access control) | Add auth and ownership model before public deployment | Open |
| No frontend, browser extension, or revision orchestration | Repository inspection (2026-12-27) | Backend API only; target V1 revision loop is not shipped | None | Implement after core verification reliability improves | Open |
| Non-atomic cross-store writes (SQLite + filesystem + Qdrant) | `docs/architecture/system-architecture.md` | Partial failures require compensation/re-indexing | Explicit rollback & `index_failed` status | Background reconciliation job | Partially mitigated |
| Real-world production behavior, concurrency, and adversarial inputs | **Not yet evaluated** | Unknown failure modes under real load or messy scans | N/A | Dedicated staging & robustness evaluation | Not yet evaluated |
