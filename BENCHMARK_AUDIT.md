# VeriDoc 60-Claim Synthetic Benchmark Audit

**Audit Date:** 2026-12-27  
**Role:** Senior ML Evaluation & Backend Reliability Engineer  
**Scope:** Read-only audit of VeriDoc's `N = 60` synthetic diagnostic benchmark (`benchmark_claims.json`). **Zero production code, ground-truth labels, or archived artifacts were modified.**  
**Companion Data:** [FAILURE_MATRIX.csv](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/FAILURE_MATRIX.csv) · [CLAIM_LEVEL_ANALYSIS.csv](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/CLAIM_LEVEL_ANALYSIS.csv)

---

## Executive Answer

**What is the biggest verified reason VeriDoc is currently below 50% accuracy?**

**Weak NLI classification by `cross-encoder/nli-MiniLM2-L6-H768` (ONNX CPU FP32)** is the single largest verified bottleneck, accounting for **17 of 31 incorrect predictions (54.8% of all errors; 28.3% of all 60 claims)** as the *primary* earliest failure stage — and appearing as a *secondary* factor in **7 more errors**. In 15 of those 17 claims, the exact ground-truth premise sentence passed retrieval, windowing, and relevance filtering intact, yet MiniLM returned `neutral` (often `N > 0.90`) or the wrong class — including **both** remaining confident false contradictions (`VM-I1`: `C = 0.957`, `SB-I3`: `C = 0.825`).

The second and third largest bottlenecks are **table-incompatible relevance filtering** (**7/31, 22.6%**) and **flattened PDF table extraction** (**4/31, 12.9%** primary; **6** secondary), which together explain almost all remaining numerical/table failures (`1/6` accuracy — and the single "correct" one, `KR-N2`, is an **accidental pass** driven by the bogus arithmetic check `1.0 > 642.0`).

---

## 1. Phase 1: Repository, Git State, and Independent Metric Verification

### 1.1 Repository & Working-Tree State
- **Current `HEAD`:** `6d3aefd` (`docs: publish VeriDoc V1 evaluation and engineering report`)
- **Recent change commits (oldest → newest):**
  - `b8d1847` — Baseline (`baseline-b8d1847`)
  - `dc5c181` — `CHG-001` (`VD-F001`): same-window arithmetic contradiction precedence
  - `6b5d790` — `CHG-002` (`VD-F002`): IDF-weighted anchor coverage & strict-subset window focusing
  - `a756697` — `CHG-003` (`VD-F003`): hybrid BM25 + dense RRF retrieval
  - `bd584d6` — `CHG-004` (`VD-F005`): conservative antecedent resolution in compound claims
- **Pre-existing user changes preserved untouched:**
  - Unstaged modification: `backend/app/services/pdf_extractor.py` (`+338 / -18` lines). Not touched or reverted.
  - Untracked experiment/archive folders under `benchmarks/archives/`, `benchmarks/results/`, `benchmarks/scratch/`, `benchmarks/scripts/compare_nli_models.py`, `benchmarks/scripts/public_dataset_adapters.py`, and `docs/architecture/research-review.md`.

### 1.2 Benchmark Inputs & Artifacts Verified
- **Dataset:** `benchmarks/archives/2026-12-22_60claim_recovery/inputs/benchmark_claims.json`
- **Independently computed SHA-256:** `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d` (matches metadata in all 5 JSON prediction files).
- **Source PDFs (3 synthetic 6-page PDFs):**
  - `Kestrel_Robotics_Employee_Handbook_2026__47b45bd0-2f90-4a4a-8406-62268b7bff56.pdf`
  - `VerveMetrics_Annual_Report_FY2025__12238f86-cb33-4498-bb81-48434393d856.pdf`
  - `SynBio_Research_Paper_2026__1ca7628c-09e7-4170-9b90-e4b44928fd66.pdf`
- **Evaluation script:** `benchmarks/results/2026-12-27_debugging_sprint/run_sprint_eval.py`
- **Policy profile:** `experimental_m1_6` (`min_decisive_probability=0.50`, `min_entailment_probability=0.80`, `min_contradiction_probability=0.75`, `min_conflict_probability=0.60`, `min_supporting_sources=1`)
- **Models & retrieval config:**
  - NLI: `cross-encoder/nli-MiniLM2-L6-H768` (ONNX CPU FP32, rev `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`, SHA-256 `807d33fffefd95ad60e2a91f54eed50a92aa53c077945a6842bb587a49a3fdf3`)
  - Embeddings: Ollama `nomic-embed-text` (`chunk_size=800`, `chunk_overlap=120`, `top_k=5`)
- **Live rerun feasibility:** Ollama is running (`localhost:11434`), but Qdrant is not listening on `localhost:6333`. Live re-execution was **not** run in order to avoid touching local Qdrant storage or overlapping with the user's in-progress `pdf_extractor.py` edit. All metrics below were **independently recomputed directly from the raw per-claim prediction JSONs**.

### 1.3 Independently Verified Metrics Across All 5 Runs (`N = 60`)

| Run Artifact | `meta.git_sha` (Pre-Commit) | Accuracy | Macro-F1 | S Prec / Rec | C Prec / Rec | Correct Abst. | FSR (`n=39`) | FCR (`n=39`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_predictions.json` | `b8d18475` | 46.7% (`28/60`) | 44.6% | 100.0% / 23.8% | 63.6% / 33.3% | 88.9% (`16/18`) | 0.0% (`0/39`) | 10.3% (`4/39`) |
| `after_fix_predictions.json` (`CHG-001`) | `b8d18475` | 48.3% (`29/60`) | 46.5% | 100.0% / 23.8% | 66.7% / 38.1% | 88.9% (`16/18`) | 0.0% (`0/39`) | 10.3% (`4/39`) |
| `vdf002_relevance_predictions.json` (`CHG-002`) | `dc5c1818` | **48.3% (`29/60`)** | **47.0%** | **100.0% / 23.8%** | **80.0% / 38.1%** | **88.9% (`16/18`)** | **0.0% (`0/39`)** | **5.1% (`2/39`)** |
| `vdf003_hybrid_rrf_predictions.json` (`CHG-003`) | `6b5d7903` | 48.3% (`29/60`) | 47.0% | 100.0% / 23.8% | 80.0% / 38.1% | 88.9% (`16/18`) | 0.0% (`0/39`) | 5.1% (`2/39`) |
| `vdf005_compound_predictions.json` (`CHG-004`) | `a756697d` | 48.3% (`29/60`) | 47.0% | 100.0% / 23.8% | 80.0% / 38.1% | 88.9% (`16/18`) | 0.0% (`0/39`) | 5.1% (`2/39`) |

**Verification Verdict:** Every single reported metric for the improved baseline matches the recomputed raw predictions exactly:
- Accuracy: `29/60 = 48.33%` (reported: 48.3%)
- Macro-F1: `46.96%` (reported: 47.0%)
- `SUPPORTED` P / R / F1: `100.0%` (`5/5`) / `23.8%` (`5/21`) / `38.5%`
- `CONTRADICTED` P / R / F1: `80.0%` (`8/10`) / `38.1%` (`8/21`) / `51.6%`
- `INSUFFICIENT_EVIDENCE` P / R / F1: `35.6%` (`16/45`) / `88.9%` (`16/18`) / `50.8%`
- FSR: `0/39 = 0.0%`, FCR: `2/39 = 5.13%`, Correct abstention: `16/18 = 88.9%`

### 1.4 Confusion Matrix (`vdf005_compound`, Rows = Ground Truth, Columns = Predicted)

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| **`SUPPORTED`** | 5 | 0 | 16 | 21 |
| **`CONTRADICTED`** | 0 | 8 | 13 | 21 |
| **`INSUFFICIENT_EVIDENCE`** | 0 | 2 | 16 | 18 |
| **Total** | **5** | **10** | **45** | **60** |

The system predicts `INSUFFICIENT_EVIDENCE` on **45 of 60 claims (75.0%)**. Every single `SUPPORTED` error (16/16) and every single `CONTRADICTED` error (13/13) is a **false abstention**.

### 1.5 Reproducibility & Documentation Gaps Observed
1. **Dirty-tree commit SHA mismatch:** Every run JSON records the *parent* commit SHA before its change was committed (`a756697d` for `vdf005`, which corresponds to `bd584d6`). No `git_dirty` flag or diff hash is logged.
2. **Doc drift in `BENCHMARK_RESULTS.md`:** [docs/evaluation/BENCHMARK_RESULTS.md](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/docs/evaluation/BENCHMARK_RESULTS.md) stops at `after_fix` (46.5% Macro-F1, 10.3% FCR), while [docs/evaluation/REGRESSION_HISTORY.md](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/docs/evaluation/REGRESSION_HISTORY.md) reflects `CHG-002`–`CHG-004` (47.0% Macro-F1, 5.1% FCR).
3. **Unverified external model score:** As documented in `BENCHMARK_RESULTS.md`, the `nli_model_comparison_v2.json` benchmark reports **model-level** numbers only (e.g., `deberta_v3_base_mfa_fp32` 93.3% synthetic / 63.9% SciFact vs. `minilm_l6_fp32` 78.3% / 50.0%). These are **not** comparable to VeriDoc's end-to-end 48.3% accuracy.

---

## 2. Phase 2 & 3: Failure Matrix and Root-Cause Analysis

### 2.1 Primary & Secondary Failure Matrix (`31` Incorrect Claims in `vdf005_compound`)

See [FAILURE_MATRIX.csv](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/FAILURE_MATRIX.csv) for machine-readable output.

| Earliest Failure Stage | Primary Count | % of 31 Errors | % of 60 Claims | Secondary Count | Primary Claim IDs |
|---|---:|---:|---:|---:|---|
| **NLI classification** | **17** | **54.8%** | **28.3%** | 7 | `KR-C1`, `KR-C2`, `KR-C3`, `KR-C4`, `KR-P1`, `SB-C2`, `SB-I3`, `SB-S1`, `SB-S2`, `SB-S3`, `VM-C3`, `VM-I1`, `VM-S1`, `VM-S2`, `VM-S3`, `VM-S4`, `VM-S5` |
| **Relevance filtering** | **7** | **22.6%** | **11.7%** | 2 | `KR-N1`, `KR-P2`, `KR-S3`, `SB-N1`, `SB-N2`, `SB-P2`, `VM-N1` |
| **PDF extraction** | **4** | **12.9%** | **6.7%** | 6 | `VM-C1`, `VM-C5`, `VM-N2`, `VM-P2` |
| **Other / unresolved** *(windowing context split)* | **2** | **6.5%** | **3.3%** | 1 | `KR-S4`, `SB-S5` |
| **Claim decomposition** | **1** | **3.2%** | **1.7%** | 3 | `VM-P1` |
| **Retrieval** | **0** | **0.0%** | **0.0%** | 2 | *(secondary on `KR-P2`, `VM-P1`)* |
| **Verdict aggregation** | **0** | **0.0%** | **0.0%** | 8 | *(secondary on `KR-C4`, `KR-N1`, `SB-C2`, `SB-N1`, `SB-N2`, `SB-S1`, `VM-N1`, `VM-N2`)* |
| **Ground-truth or annotation ambiguity** | **0** | **0.0%** | **0.0%** | 0 | — |
| **TOTAL INCORRECT** | **31** | **100.0%** | **51.7%** | **29** | — |

### 2.2 Detailed Verification of Reason Codes Across All 31 Errors
- `NEUTRAL_ONLY`: **18/31 (58.1%)** — 9 `SUPPORTED`, 9 `CONTRADICTED`
- `NO_RELEVANT_EVIDENCE`: **4/31 (12.9%)** — `KR-N1`, `SB-N1`, `VM-N1`, `VM-P1`
- `CONTRADICTED_BY_EVIDENCE` *(false contradiction)*: **2/31 (6.5%)** — `VM-I1`, `SB-I3`
- `WEAK_CONTRADICTION_ONLY`: **2/31 (6.5%)** — `KR-C4` (`C=0.693`), `SB-S3` (`C=0.545, E=0.426`)
- `WEAK_ENTAILMENT_ONLY`: **2/31 (6.5%)** — `SB-S1` (`E=0.694`), `VM-P2` (both sub-claims; `A1` is wrong-polarity `E=0.758`!)
- Mixed compound sub-claims: **3/31 (9.7%)** — `KR-P1` (`SUPPORTED` + `WEAK_CONTRADICTION_ONLY`), `KR-P2` (`NEUTRAL_ONLY` + `NO_RELEVANT_EVIDENCE`), `SB-P2` (`SUPPORTED` + `NO_RELEVANT_EVIDENCE`)

### 2.3 Most Frequently Occurring Failure Patterns (Observed Facts)

1. **MiniLM collapses near-verbatim factual claims to `NEUTRAL` (15/31 errors):**
   - `VM-S1` (`N=0.986`), `VM-S2` (`N=0.905`), `VM-S3` (`N=0.995`), `VM-S4` (`N=0.985`), `VM-S5` (`N=0.993`), `SB-S2` (`N=0.914`/`0.966`) all keep the exact source sentence word-for-word (`cov=0.52..0.94`), yet `MiniLM2-L6-H768` returns `neutral`.
   - `KR-C1` (`N=0.893`), `KR-C2` (`N=0.871`), `KR-C3` (`N=0.778`), `VM-C3` (`N=0.909`) all keep exact exception/negation sentences, yet MiniLM misses the contradiction.
2. **Multi-row table claims fail relevance gating (5/31 errors: `KR-N1`, `VM-N1`, `SB-N1`, `SB-N2`, `SB-P2`):**
   - Because each row is indexed as an isolated line window, no single row can reach the `0.50` anchor-coverage threshold (actual coverages: `0.169`–`0.380`).
   - Additionally, `vervemetrics p2` contains literal semicolon artifacts baked into the PDF text itself (`R&D;`, `S&M;`, `G&A;`).
3. **Flattened single-line tables lose column-header binding (4/31 errors: `VM-C1`, `VM-C5`, `VM-N2`, `VM-P2`):**
   - In `VM-P2[A1]`, the claim reverses the direction (`"decreased from 114% in FY2024 to 111% in FY2025"`), while the table states `FY2025=114%, FY2024=111%`. MiniLM scored **`E=0.758`** (wrong polarity!), saved from a false `SUPPORTED` verdict *only* by the `0.80` entailment gate.
4. **Single-sentence windowing severs qualifying context (2/31 errors: `KR-S4`, `SB-S5`):**
   - In `KR-S4`, the lab names (`Austin Robotics Lab`, `Portland Prototyping Bay`) appear in the preceding section heading (rejected separately at `cov=0.470`), leaving the kept policy sentence looking ungrounded (`N=0.994`).
   - In `SB-S5`, the `50,000 metric tons/year` scale appears in the preceding sentence, leaving the kept CapEx/OpEx sentence looking ungrounded (`N=0.990`).
5. **Conservative compound decomposition + sub-claim follow-through (`VM-P1`, `KR-P1`, `KR-P2`, `SB-P2`):**
   - `CHG-004` lifted decomposition from `1/6` to `4/6` and enabled `KR-P1[A0]` (`E=0.973`) and `SB-P2[A0]` (`E=0.978`) to verify. However, end-to-end accuracy moved `0.0 pp` because sibling sub-claims still hit NLI (`KR-P1[A1]`, `KR-P2[A0]`) or table/coverage failures (`KR-P2[A1]`, `SB-P2[A1]`).

---

## 3. Correct Abstentions, Confidently Wrong Verdicts, and Accidental Passes

### 3.1 Confidently Wrong Predictions (False Verdicts, `2/60`)
Both are `INSUFFICIENT_EVIDENCE → CONTRADICTED` (**FCR = `2/39 = 5.1%`**, **FSR = `0/39 = 0.0%`**):
- **`VM-I1`** (`C = 0.957`): Premise `"Sincerely, Julian Mercer, Chief Executive Officer, VerveMetrics Holdings Corp. (February 26, 2026)."` vs. claim `"became Chief Executive Officer... in 2021"`. MiniLM conflates the letter date with the appointment year.
- **`SB-I3`** (`C = 0.825` / `0.817`): Premise `"exceeded 82 million metric tons in 2024"` vs. claim `"was 85.4 million metric tons"`. Logically consistent lower bound, misclassified as contradiction.

### 3.2 Accidental Passes / Hidden Bugs Inside "Correct" Verdicts (`2/29` Correct)
Auditing all 60 claims (not just failures) uncovered **two critical silent defects** masked by the 48.3% headline number:
1. **`KR-N2` (Accidental Pass — Broken Arithmetic Expression):**
   - Claim: `"...more than 70% of the company's 642 active personnel are based at the Portland headquarters."`
   - Actual: `CONTRADICTED` (`ARITHMETIC_CONTRADICTION`), **matching ground truth**.
   - **Verified trace defect:** `DET_FINDING = {'kind': 'comparison', 'verdict': 'CONTRADICTED', 'expression': '1.0 > 642.0', 'reason': 'Computed 1.0 > 642.0: claim is false.'}`. The deterministic comparator parsed `January 1` (`1.0`) vs. `642` instead of `418 / 642 = 65.11% > 70%`.
2. **`SB-C3` (Spurious Secondary Contradiction):**
   - Pg 1 exact premise correctly returned `C = 0.990`. However, an unrelated pg 5 sentence about mixed municipal waste **also** returned `C = 0.972`.

### 3.3 Correct Abstentions (`16/18 = 88.9%`)
- **All 9 `unrelated_absent` claims** (`KR-U1..U3`, `VM-U1..U3`, `SB-U1..U3`) correctly abstained via `NO_RELEVANT_EVIDENCE` (`0` windows kept).
- **7 of 9 `insufficient_relevant` claims** (`KR-I1`, `KR-I2`, `KR-I3`, `VM-I2`, `VM-I3`, `SB-I1`, `SB-I2`) correctly abstained (4 via `NO_RELEVANT_EVIDENCE`, 3 via `NEUTRAL_ONLY` with `N = 0.953..0.986`).
- **Implication:** VeriDoc's safety layer is genuinely strong against completely absent claims, and the `CHG-002` IDF relevance update reduced irrelevant kept windows from `30/92 (32.6%)` to `10/65 (15.4%)` while eliminating both baseline `SUPPORTED → CONTRADICTED` errors (`VM-S3`, `SB-S3`).

---

## 4. Facts vs. Hypotheses vs. Recommendations

| Type | Statement |
|---|---|
| **Observed Fact** | Replacing dense-only retrieval with BM25+dense RRF (`CHG-003`) lifted target-chunk Recall@5 from `78.1%` to `87.5%`, yet end-to-end accuracy stayed `48.3%` because newly recovered chunks (`VM-S4`, `VM-C3`) hit MiniLM `NEUTRAL_ONLY` (`N=0.985`, `N=0.909`). |
| **Observed Fact** | In `vdf005`, `17/31` errors occur at NLI with exact premise text already kept; `11/31` errors involve flattened tables or multi-row coverage failures; `KR-N2` passed only via an erroneous `1.0 > 642.0` comparison. |
| **Hypothesis** | Switching NLI from `MiniLM2-L6-H768` to `DeBERTa-v3-base-mnli-fever-anli` (FP32, cached locally) will recover a large fraction of the `15` clean-premise `NEUTRAL_ONLY` / weak-score failures without raising FSR, based on its separate model-level benchmark (`93.3%` / `0.0%` FSR on `veridoc_synth_cal_180`; `63.9%` / `3.3%` FSR on `scifact_dev_180`). **Must be verified end-to-end.** |
| **Hypothesis** | Integrating structured table extraction (headers + column→value pairs) + numeric-bound/ratio guards will unlock the `1/6` numerical/table bucket and fix `VM-P2`'s wrong-polarity risk. |
| **Recommendation** | Do **not** tune NLI thresholds downward on `MiniLM` (risks turning `VM-P2`'s `E=0.758` into a false `SUPPORTED`), and do **not** adopt `deberta_v3_base_mfa_int8` (23.3% FSR on SciFact). Follow the prioritized experiments in [EXPERIMENT_ROADMAP.md](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/EXPERIMENT_ROADMAP.md). |
