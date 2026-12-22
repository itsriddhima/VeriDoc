# VeriDoc M1.8.1: Benchmark Preservation & Independent Reconstruction Report

**Date:** 2026-12-22  
**Archive Location:** `benchmarks/archives/2026-12-22_60claim_recovery/`  
**Mode:** Read-only preservation & independent audit (no source code, tests, DBs, Qdrant collections, or Git history modified).

---

## 1. Preservation & Integrity Verification

All recovered artifacts from the December 22, 2026 60-claim evaluation (`16:50–17:06`), along with the 3 source PDFs, Git working-tree state, backend config snapshot, and Qdrant/SQLite contamination inventory, have been archived and verified:

- **18/18 copied file pairs verified** against original file sizes and SHA-256 hashes (**0 mismatches**).
- **22 archived files** checksummed in [artifact_checksums.sha256](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/artifact_checksums.sha256).
- **Git state preserved without modifying Git history:**
  - `HEAD`: `722cf74d01eb5586f98c6deec250e99bd181a16a` on `main` ([HEAD.txt](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/git/HEAD.txt))
  - Tracked diff: `7 files changed, 962 insertions(+), 63 deletions(-)` ([working_tree_tracked.patch](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/git/working_tree_tracked.patch))
  - Untracked file: [test_evidence_windowing.py](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/git/test_evidence_windowing.py)
  - Status: [status.txt](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/git/status.txt)
- **Qdrant/SQLite contamination inventory:** [inventory.json](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/qdrant_inventory/inventory.json) — 81 total Qdrant points (51 benchmark PDFs, 20 unrelated Northstar PDFs, 10 orphaned `source_type="web"` test points with no SQLite backing and no page metadata).

---

## 2. Independent Metric Recalculation (`raw_results_canonical.json`)

Recalculated directly from [raw_results_canonical.json](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/predictions/raw_results_canonical.json) ($N = 60$, 60 unique claim IDs, 0 duplicates, 60/60 HTTP `200`, 0 API errors):

| Scope | $N$ | Acc | Macro-F1 | `SUPPORTED` P / R / F1 | `CONTRADICTED` P / R / F1 | `INSUFFICIENT` P / R / F1 | FSR | FCR | Abstention |
|---|---:|---:|---:|---|---|---|---:|---:|---:|
| **Consolidated** | 60 | **28.33%** (17/60) | **24.89%** | 50.0% / 4.8% / 8.7% | 28.6% / 38.1% / 32.7% | 26.7% / 44.4% / 33.3% | **2.56%** (1/39) | **51.28%** (20/39) | **44.44%** (8/18) |
| Kestrel | 20 | 30.00% (6/20) | 27.22% | 100.0% / 14.3% / 25.0% | 20.0% / 14.3% / 16.7% | 28.6% / 66.7% / 40.0% | 0.00% (0/13) | 30.77% (4/13) | 66.67% (4/6) |
| VerveMetrics | 20 | 30.00% (6/20) | 23.56% | 0.0% / 0.0% / 0.0% | 28.6% / 28.6% / 28.6% | 30.8% / 66.7% / 42.1% | 0.00% (0/13) | 38.46% (5/13) | 66.67% (4/6) |
| SynBio | 20 | 25.00% (5/20) | 14.49% | 0.0% / 0.0% / 0.0% | 31.2% / 71.4% / 43.5% | 0.0% / 0.0% / 0.0% | 7.69% (1/13) | 84.62% (11/13) | 0.00% (0/6) |

- **Sub-categories:** Numerical/Table accuracy = **1/6 (16.7%)**; Compound decomposition success (`is_decomposed=True` and `decomposition_limitation=None`) = **2/6 (33.3%)**.
- **Retrieval & windowing:** Expected page appeared in retrieved passages for **51/51** claims with a ground-truth page (`100%`). Across **1,692** evaluated windows, **0** lacked `locator.page_number`; **1,214 (71.75%)** were either from a non-expected page or belonged to the 9 `unrelated_absent` claims (`expected_page=None`).
- **Latency ($N=60$):** Server `total_ms` mean = **8,365.4 ms**, median = **7,432.6 ms**, p95 = **14,209.4 ms** (NLI inference = **69.6%** of total time at `5,825.8 ms` mean; retrieval/embedding = **30.0%** at `2,508.5 ms` mean). Client mean = **8,382.8 ms**.

---

## 3. Ground-Truth Validation (60 Claims)

All 60 claims in `benchmark_claims.json` were independently checked against the extracted text of all 18 pages across the 3 archived source PDFs. Full row-by-row results are in [claim_level_audit.csv](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/claim_level_audit.csv).

- **60/60 expected labels are valid (`ground_truth_valid = YES`)**, including all 6 numerical calculations (`KR-N1`, `KR-N2`, `VM-N1`, `VM-N2`, `SB-N1`, `SB-N2`), all footnote/exception traps (`KR-C1`, `KR-C2`, `KR-C3`, `VM-C2`), and all 9 `insufficient_relevant` + 9 `unrelated_absent` claims.
- **Minor annotation note (3 compound claims):** `KR-P2`, `VM-P2`, and `SB-P2` each span two PDF pages, whereas `benchmark_claims.json` records only one page in `page` (e.g., `VM-P2` records `page=1` for NRR while `1,840 customers` is on `p.3`). Their `CONTRADICTED` labels remain 100% valid.

---

## 4. Failure Attribution (43 Failures) & Accidentally Correct Passes

Full claim-by-claim failure attribution is recorded in [failure_analysis.csv](file:///C:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/archives/2026-12-22_60claim_recovery/failure_analysis.csv).

### Ranked Primary Failure Categories ($N = 43$)

| Rank | Primary Failure Category | Count | Share | Claim IDs |
|---:|---|---:|---:|---|
| 1 | **Irrelevant evidence** | 17 | 39.5% | `KR-I2`, `KR-U1`, `KR-P1`, `VM-S3`, `VM-S4`, `VM-S5`, `VM-U2`, `SB-S1`, `SB-S3`, `SB-S4`, `SB-S5`, `SB-I1`, `SB-I3`, `SB-U1`, `SB-U2`, `SB-U3`, `SB-P1` |
| 2 | **NLI model limitation** | 7 | 16.3% | `KR-C1`, `KR-C2`, `KR-C3`, `VM-C1`, `VM-C3`, `VM-C5`, `SB-C2` |
| 3 | **Numerical reasoning limitation** | 6 | 14.0% | `KR-N1`, `KR-N2`, `VM-N1`, `VM-N2`, `SB-C4`, `SB-N1` |
| 4 | **Sentence segmentation** | 5 | 11.6% | `KR-S1`, `VM-S1`, `VM-I1`, `SB-S2`, `SB-I2` |
| 5 | **Evidence-window construction** | 4 | 9.3% | `KR-S3`, `KR-S4`, `KR-P2`, `VM-S2` |
| 6 | **Claim decomposition** | 2 | 4.7% | `VM-P1`, `VM-P2` |
| 7 | **Verdict aggregation** | 1 | 2.3% | `KR-S2` |
| 8 | **Policy threshold** | 1 | 2.3% | `KR-C4` |

### Accidentally Correct Predictions (Among the 17 "Correct" Claims)

Out of 17 nominally correct predictions, **8** were `INSUFFICIENT_EVIDENCE` abstentions (`NEUTRAL_ONLY` or `WEAK_CONTRADICTION_ONLY`) and **9** were decisive (`SUPPORTED`: 1, `CONTRADICTED`: 8). Inspecting the decisive NLI drivers for those 9 reveals:
- **2 purely accidentally correct predictions (100% wrong evidence):**
  - `SB-N2` (expected `CONTRADICTED`, predicted `CONTRADICTED`): Claim is about Table 1 $T_m$ difference (`18.0°C` vs `23.6°C`). The **only** decisive driver was `p3 contradiction(0.860)` on **Section 3.2 HPLC selectivity** (`89.2% TPA and 2.2% MHET`).
  - `SB-P2` (expected `CONTRADICTED`, predicted `CONTRADICTED`): Claim is about CSTR conditions & `CascPET-4M-DS` half-life. The **only** decisive driver was `p3 contradiction(0.916)` on **Section 3.2 HPLC selectivity**.
- **3 partially contaminated correct predictions** (had a valid contradicting window *plus* unrelated false-contradiction windows): `KR-C5` (included `p2` overtime `C=0.836`), `SB-C3` (included `p3` HPLC `C=0.916` and `p6` Funding `C=0.768`), `SB-C5` (included `p4` immobilization `C=0.876`), and `VM-C4` (included `p6` guidance `C=0.820`).
- **True clean decisive passes:** Only **3/9** (`KR-S5`, `VM-C2`, `SB-C1` — though `SB-C1` also fired on `p2` substrates). Effective non-accidental decisive accuracy is therefore even lower than `17/60`.

---

## 5. Confirmed Defects vs. Hypotheses

### Confirmed Defects (Observed in Code & `raw_results_canonical.json`)
1. **Unrelated windows trigger high-confidence NLI false contradictions (`0.75–0.99`):** Caused **17/43 (39.5%)** primary failures and **2** accidental passes (`SB-N2`, `SB-P2`), driving the **51.3% FCR**.
2. **Abbreviation-unsafe sentence splitting in `split_sentences`:** Shattered **5/60** claims (`Inc.`, `Dr.`, `Corp.`, `E.`, `Prof.`) into fragments (`KR-S1`, `VM-S1`, `VM-I1`, `SB-S2`, `SB-I2`).
3. **`_POTENTIAL_COMPOUND_CUE` false-positive override:** In `KR-S2`, `AC[0]` scored `E=0.971` (`SUPPORTED`), but `"and"` in a noun phrase triggered `decomposition_limitation`, overriding `SUPPORTED` → `INSUFFICIENT_EVIDENCE`.
4. **Asymmetric UUID normalization in `POST /api/v1/verify`:** Confirmed by `raw_results.json` (`60/60` `NO_EVIDENCE` when using SQLite unhyphenated IDs) vs `raw_results_canonical.json`.
5. **NLI failure on numerical/table/comparison claims:** `0/6` genuine numerical passes (`SB-N2` was accidental; `SB-C4` predicted `SUPPORTED` `E=0.84` on `$1.18/kg < $1.04/kg`).

### Hypotheses (Require Controlled Ablation to Quantify)
- How much of the remaining `SUPPORTED` recall loss after fixing irrelevant windows is due to `window_2` boundary truncation vs `min_entailment_probability=0.80` vs `pypdf` table flattening.
- Whether `cross-encoder/nli-MiniLM2-L6-H768` can achieve acceptable FCR on domain PDFs even with a relevance filter, or whether a stronger/domain-adapted NLI model is required.

---

## 6. Trustworthiness as a Development Baseline

**Verdict: Trustworthy as a *diagnostic historical snapshot* (now that all artifacts are archived), NOT as an ongoing clean-room baseline.**
- The **ground truth (60/60)** and **raw predictions** are valid and informative for diagnosing failure modes.
- However, the repo currently has **uncommitted edits** to 4 core services (`962 insertions`), **polluted Qdrant state** (10 orphaned `web` points + 2 Northstar PDFs), and **no train/dev/test separation** if we tune on these same 60 claims. We must freeze a clean commit, isolate Qdrant, and establish a clean-room baseline before measuring any fixes.

---

## 7. Recommended Next Engineering Milestone

**Milestone M1.8.2 — Clean-Room Baseline & Core Pipeline Hygiene (Before Any Threshold Tuning):**
1. **Commit/reconcile** the pending working-tree edits and **fix `POST /api/v1/verify` UUID normalization** so SQLite and canonical IDs behave identically.
2. **Isolate & clean Qdrant** (`veridoc_chunks` must contain only backed documents, never test `web` points).
3. **Fix deterministic front-end bugs first** (proven by 10/43 failures):
   - Abbreviation-safe `split_sentences` (5 failures).
   - Prevent `_POTENTIAL_COMPOUND_CUE` from overriding `SUPPORTED` on simple noun-phrase conjunctions (`KR-S2`) and fix compound decomposition (`VM-P1`, `VM-P2`).
4. **Re-run on a clean, pinned Git SHA** and evaluate **retrieval/window relevance filtering** carefully (explicitly measuring *contradiction recall* so we don't discard genuine cross-page contradictions), keeping a held-out split separate from any calibration set.
