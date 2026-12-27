# VeriDoc Experimental Roadmap

**Date:** 2026-12-27  
**Basis:** Verified audit of `vdf005_compound_predictions.json` (`N = 60`, `29/60 = 48.3%` accuracy, `47.0%` Macro-F1, `31` incorrect claims, `2` accidental/spurious passes).  
**Status:** Planning only — **none of the experiments below have been implemented during this audit.**

---

## 1. Prioritized Improvement Matrix

All rankings are grounded in the verified failure counts from [FAILURE_MATRIX.csv](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/FAILURE_MATRIX.csv) and existing repository artifacts.

| Rank | Experiment | Evidence Targeted (`31` errors + `2` silent bugs) | Expected Accuracy Gain (60-claim synth.) | False-Verdict Risk (FSR / FCR) | Implementation Complexity | Runtime / Memory Impact (CPU) | Regression Risk |
|---:|---|---|---:|---|---|---|---|
| **1** | **Swap NLI to `deberta_v3_base_mfa_fp32` + calibrate on `dev`** (`Xenova/DeBERTa-v3-base-mnli-fever-anli`, already cached) | **17 primary** + 7 secondary NLI errors (`KR-C1..C4`, `VM-S1..S5`, `VM-C3`, `VM-I1`, `SB-S1..S3`, `SB-C2`, `SB-I3`, `KR-P1`) | **High** (`+15` to `+25 pp` plausible on clean-premise claims; unverified end-to-end) | **Low–Medium** (model-level FSR `0.0%` synth / `3.3%` SciFact; **do NOT use INT8** due to `23.3%` SciFact FSR) | **Low** (config/provider swap + calibration check) | **Medium** (704 MB ONNX vs. 313 MB; ~3–4× slower NLI stage, still minor vs. ~2.3s Ollama retrieval) | **Low** (reversible via config flag) |
| **2** | **Structured PDF table extraction + column/row binding + table-aware windowing** *(finish/evaluate in-progress `pdf_extractor.py`)* | **4 primary** (`VM-C1`, `VM-C5`, `VM-N2`, `VM-P2`) + **5 table-row relevance errors** (`KR-N1`, `KR-P2`, `VM-N1`, `SB-N1`, `SB-N2`, `SB-P2`) | **High** (`+8` to `+15 pp` across table/numeric claims) | **Low** (reduces wrong-polarity errors like `VM-P2`'s `E=0.758` by binding column headers!) | **Medium** (PyMuPDF table extraction + Qdrant re-index + unit tests) | **Low** (slight ingestion-time cost; negligible query-time cost) | **Medium** (changes chunking/IDs; requires full re-index + regression run) |
| **3** | **Fix deterministic arithmetic comparator (`KR-N2`) + add multi-row numeric & bound checks** | **1 accidental pass** (`KR-N2`: `1.0 > 642.0`) + secondary on **6 numeric/table errors** (`KR-N1`, `VM-N1`, `VM-N2`, `SB-N1`, `SB-N2`, `SB-C2`) + `SB-I3` bound check | **Medium** (`+5` to `+10 pp`, plus fixes `KR-N2` truthfulness) | **Low–Medium** (must enforce strict entity/unit/date exclusion so dates like `Jan 1` never parse as values) | **Medium** (strict parser + unit tests) | **Negligible** (`< 1 ms` per claim) | **Low** (conservative abstention when operand binding is uncertain) |
| **4** | **Adjacent-sentence context windowing (heading/antecedent carry-over)** | **2 primary** (`KR-S4`, `SB-S5`) + helps `KR-S3` | **Low–Medium** (`+3` to `+5 pp`) | **Low–Medium** (larger windows can admit noisy neighbor sentences, so keep strict subset focusing) | **Low–Medium** | **Low** (slight NLI token increase) | **Medium** (must test against `SB-S3` & `KR-P1` regressions) |
| **5** | **Multi-row table relevance preservation** | Complements Rank 2 for `KR-N1`, `VM-N1`, `SB-N1`, `SB-N2`, `SB-P2`, `KR-P2` | **Medium** (only after Rank 2 gives table rows structured headers) | **Low** | **Low–Medium** | **Low** | **Low–Medium** |
| **6** | **Audit & tighten compound-claim decomposition (`VM-P1`) + sub-claim gating** | **1 primary** (`VM-P1`) + **3 false `decomp_lim` warnings** (`VM-S5`, `SB-S1`, `SB-S2`) | **Low** (`+1.7` to `+3.3 pp`) | **Low** | **Medium** | **Low** (only extra latency when splitting) | **Low** |
| **7** | **Evaluation harness hygiene (`git_dirty`, provenance-hit metric, doc sync)** | Fixes reproducibility gaps & catches accidental passes (`KR-N2`) automatically | **0 pp** *(measurement quality, not model quality)* | **None** | **Very Low** | **None** | **None** |

---

## 2. Recommended First Three Experiments

### Experiment 1 (Run First): Controlled End-to-End NLI Swap (`deberta_v3_base_mfa_fp32`)
- **Hypothesis:** Replacing `cross-encoder/nli-MiniLM2-L6-H768` with the locally cached `Xenova/DeBERTa-v3-base-mnli-fever-anli` (FP32, ONNX) — keeping **every other component frozen** at `bd584d6` — will fix the majority of the **17 primary NLI failures** (especially near-verbatim `SUPPORTED` claims `VM-S1..S5`, `SB-S2` and exception/negation `CONTRADICTED` claims `KR-C1..C4`, `VM-C3`) while keeping `FSR` near `0%`.
- **Single isolated change:** NLI model only (no threshold lowering, no `pdf_extractor.py` changes yet).
- **Success criteria:**
  - Accuracy rises substantially above `48.3%` (target `≥ 65%` on the 60-claim synthetic diagnostic set) AND `SUPPORTED` recall improves meaningfully above `23.8%`.
  - `FSR ≤ 2.6%` (`≤ 1/39`) and `FCR ≤ 5.1%` (`≤ 2/39`).
  - Record exact NLI stage latency (`ms`), total P95 latency, peak RSS (`MiB`), and `git_sha` + `git_dirty=false`.
- **Stop / rollback condition:** If `FSR > 5.0%` or peak RSS causes memory pressure on the 16 GB host, keep `MiniLM` as default and evaluate calibration thresholds separately on a dev split.
- **Note on INT8:** Explicitly **do not** swap in `deberta_v3_base_mfa_int8` without full recalibration due to its previously measured `23.3%` FSR on SciFact.

### Experiment 2 (Run Second): Structured Table Extraction Evaluation (`pdf_extractor.py` + Re-index)
- **Hypothesis:** Completing and isolating the in-progress PyMuPDF table-aware extractor (emitting self-contained row/header/column/unit records per table row + footnote links, plus clean Qdrant re-indexing) will resolve the **4 primary PDF extraction failures** (`VM-C1`, `VM-C5`, `VM-N2`, `VM-P2`) and prevent `VM-P2`'s dangerous wrong-polarity entailment (`E=0.758`).
- **Single isolated change:** Structured table extraction & re-indexing (run *both* on the `MiniLM` baseline and on top of Experiment 1's winning NLI model so effects are attributable).
- **Success criteria:**
  - Gold table rows carry explicit header/column/unit text inside their indexed window (verified automatically by unit tests on `kestrel p3/p4`, `vervemetrics p1/p2/p4`, `synbio p3/p4`).
  - `VM-P2[A1]` no longer produces entailment (`E < 0.50`) on the reversed-direction claim.
  - Non-table claims suffer `0` regressions.

### Experiment 3 (Run Third): Strict Arithmetic Operand Binding (`KR-N2` Fix) + Numerical Bound Guard (`SB-I3`)
- **Hypothesis:** Tightening deterministic numeric/comparison extraction to (a) ignore calendar dates/ordinals/IDs as numeric operands (eliminating `KR-N2`'s bogus `1.0 > 642.0` pass), (b) require matching unit/metric binding, and (c) encode one-sided inequality bounds (`"exceeded X"` cannot contradict `"was Y"` when `Y > X`) will fix `KR-N2`'s provenance correctness and `SB-I3`'s false contradiction, and provide the safe foundation for multi-row sums/ratios (`KR-N1`, `VM-N1`, `VM-N2`, `SB-N1`, `SB-N2`).
- **Single isolated change:** Deterministic numeric reasoning module only + comprehensive unit tests.
- **Success criteria:**
  - `KR-N2` either computes `418 / 642 = 0.6511 > 0.70 → False` or abstains conservatively — **never** evaluates `1.0 > 642.0`.
  - `SB-I3` (`85.4` vs `"exceeded 82"`) is **not** predicted `CONTRADICTED`.
  - `0` new false `SUPPORTED` or false `CONTRADICTED` errors across all 60 claims.

---

## 3. Parallel Non-Blocking Track: Real-World Evaluation Setup
In parallel with Experiments 1–3, execute [REAL_WORLD_EVALUATION_PLAN.md](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/REAL_WORLD_EVALUATION_PLAN.md) starting with the **6-PDF dev split (~120 claims)** so that any threshold calibration or arithmetic rule adjustment after Experiment 1 is validated on **independent real PDFs** rather than overfit to the 60 synthetic claims.
