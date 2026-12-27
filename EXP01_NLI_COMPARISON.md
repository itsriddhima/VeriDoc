# Experiment 01: Controlled NLI Model Comparison (MiniLM vs. DeBERTa-v3-base FP32)

**Date:** 2026-12-27  
**Experiment:** EXP01 — Frozen-Evidence NLI Comparison  
**Scope:** Strictly controlled, read-only evaluation using the exact saved evidence windows from `vdf005_compound_predictions.json` (`N = 60` claims, `64` atomic claims, `65` claim-evidence pairs across `43` claims; `17` claims with `0` kept windows). **Zero production code, ground-truth labels, retrieval, or relevance filtering were modified. No INT8 model was used.**  
**Deliverables:**
- [EXP01_NLI_COMPARISON.md](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/EXP01_NLI_COMPARISON.md)
- [EXP01_NLI_PREDICTIONS.csv](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/EXP01_NLI_PREDICTIONS.csv)
- [EXP01_CONFUSION_MATRICES.json](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/EXP01_CONFUSION_MATRICES.json)
- Runner: [run_exp01_nli_comparison.py](file:///c:/Users/Riddhi/Desktop/riddhima-work/VeriDoc/benchmarks/scripts/run_exp01_nli_comparison.py)

---

## Executive Answers

1. **Which model performed better?**  
   **`deberta_v3_base_mfa_fp32` (`Xenova/DeBERTa-v3-base-mnli-fever-anli`, FP32 ONNX) decisively outperformed `cross-encoder/nli-MiniLM2-L6-H768`.**  
   Under the exact frozen `vdf005` evidence and `experimental_m1_6` policy (`min_entail=0.80`, `min_contra=0.75`, `min_conflict=0.60`, `min_decisive=0.50`):
   - **Accuracy:** `48.3%` (`29/60`) → **`63.3%` (`38/60`)** (**`+15.0 pp`**, `+9` claims net)
   - **Macro-F1:** `47.0%` → **`61.7%`** (**`+14.7 pp`**)
   - **43-claim evidence subset Accuracy:** `37.2%` (`16/43`) → **`58.1%` (`25/43`)** (**`+20.9 pp`**)
   - **Even without arithmetic overrides:** `45.0%` (`27/60`) → **`60.0%` (`36/60`)** (**`+15.0 pp`**)

2. **Which failure cases improved?**  
   **9 claims flipped from incorrect to correct** (`0` flipped from correct to incorrect):
   - **6 `CONTRADICTED` recovered:** `KR-C1`, `KR-C2`, `KR-C4`, `VM-C3`, `VM-C5`, `SB-C2`
   - **1 compound `CONTRADICTED` recovered:** `VM-P2` (fixed both `A0`: `E=0.483 → 0.978` and wrong-polarity `A1`: `E=0.758 → C=0.814`)
   - **1 `SUPPORTED` recovered:** `SB-S3` (`C=0.545 → E=0.932`)
   - **1 false contradiction fixed:** `SB-I3` (`C=0.825/0.817 → N=0.989/0.986`, restored to correct `INSUFFICIENT_EVIDENCE`)
   - Also improved at the pair level without changing final verdict: `SB-S1` (`E=0.694 → 0.968`, still blocked by false `decomposition_limitation` flag) and `SB-C4` (MiniLM wrong `E=0.956` → DeBERTa `C=0.506`, right polarity).

3. **Which cases became worse?**  
   - **0 claims regressed from correct to incorrect.**
   - **1 claim changed error type (same correctness = `False`):** **`KR-P1`** (ground truth `SUPPORTED`). MiniLM predicted `INSUFFICIENT_EVIDENCE` (`SUPPORTED_BY_ENTAILMENT; WEAK_CONTRADICTION_ONLY`). DeBERTa fixed the actual vesting window (`C=0.563 → N=0.537, E=0.452`), **but** emitted a spurious high-confidence contradiction (`C=0.924`) on an adjacent non-vesting eligibility/match window — flipping `KR-P1` to **`CONTRADICTED`** (a new `SUPPORTED → CONTRADICTED` error).
   - **`VM-I1`** (ground truth `INSUFFICIENT_EVIDENCE`) remained a false contradiction and became **more confident** (`C=0.957 → C=0.994`).
   - **`VM-N2`** (ground truth `CONTRADICTED`) shifted from `NEUTRAL` (`N=0.941`) to wrong-class weak `entailment` (`E=0.593`), which was caught and blocked by the deterministic `entailment_guard` (`ENTAILMENT_NOT_TRUSTED`).

4. **Did false-supported or false-contradicted errors increase?**  
   - **FSR (`n = 39`):** **`0.0%` (`0/39`) → `0.0%` (`0/39`)** — **did not increase** (and without arithmetic overrides, DeBERTa *reduced* FSR from `2.6%` (`1/39`) to `0.0%` (`0/39`)).
   - **FCR (`n = 39`):** **`5.1%` (`2/39`) → `5.1%` (`2/39`)** — **same count, different composition**: `SB-I3` (`INSUFFICIENT_EVIDENCE → CONTRADICTED`) was eliminated, while `KR-P1` (`SUPPORTED → CONTRADICTED`) was introduced. (Under `legacy 0.50` no-arithmetic, DeBERTa cut FCR in half from `10.3%` (`4/39`) to `5.1%` (`2/39`).)

5. **What was the latency and RAM difference?**  
   Measured in **isolated subprocesses** (`CPUExecutionProvider`, `intra_op_num_threads=4`, `inter_op_num_threads=1`, `batch_size=8`, identical warm-up excluded):
   - **ONNX size:** `313.43 MB` → **`704.35 MB`** (**`2.25×`**)
   - **Load time:** `1,774.7 ms` → **`5,237.1 ms`** (**`2.95×`**)
   - **Total NLI time (65 pairs):** `8.83 s` → **`21.01 s`** (**`2.38×`**)
   - **Per-pair latency (batched mean / p95):** `135.9 / 214.2 ms` → **`323.2 / 503.2 ms`** (**`2.38×`**)
   - **Per-pair latency (unbatched mean / p95):** `132.5 / 214.2 ms` → **`301.6 / 491.7 ms`** (**`2.28×`**)
   - **Peak RSS (isolated process):** `428.2 MB` → **`1,043.4 MB`** (**`+615.2 MB` / `2.44×`**; fits comfortably on a 16 GB host, though meaningfully heavier)

6. **Is there enough evidence to proceed to full-pipeline testing?**  
   **Yes — proceed to Experiment 01b / full-pipeline testing with DeBERTa FP32 (NOT production rollout yet).** The gain (`+15.0 pp` accuracy, `+14.7 pp` Macro-F1, `0` regressions, `0.0%` FSR) is large and verified with exact parity on MiniLM (`max_prob_diff = 0.000000`). **Two blockers must be noted before production integration:**
   1. The locally cached `Xenova/DeBERTa-v3-base-mnli-fever-anli` snapshot is **missing `tokenizer_config.json`**, which `CrossEncoderNLIProvider._load_runtime()` currently requires.
   2. `VM-S1..S5` (`N = 0.989..0.999` on *both* models) revealed a **non-NLI root cause**: evidence chunks lack document-level entity/subject binding (`"We"` / omitted `"VerveMetrics"`), so swapping NLI alone cannot fix those `SUPPORTED` claims. Full-pipeline evaluation should also monitor the spurious-contradiction pattern seen on `KR-P1[A1]` and `VM-I1` on an independent real-world dev split before adopting DeBERTa as default.

---

## 1. Experiment Setup & Parity Verification

| Parameter | MiniLM (Baseline) | DeBERTa FP32 (Candidate) |
|---|---|---|
| **Model ID** | `cross-encoder/nli-MiniLM2-L6-H768` | `Xenova/DeBERTa-v3-base-mnli-fever-anli` |
| **Revision** | `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` | `72a1ce83a0144efaf828b3c3844320a61197a53d` |
| **ONNX Artifact** | `onnx/model.onnx` (`313.43 MB`, FP32) | `onnx/model.onnx` (`704.35 MB`, FP32 — **no INT8**) |
| **ONNX SHA-256** | `807d33fffefd95ad...49a3fdf3` | `e57f99375329a231...2c93fdad4` |
| **Architecture / `model_type`** | `roberta` | `deberta-v2` |
| **`id2label` Mapping** | `{0: contradiction, 1: entailment, 2: neutral}` | `{0: entailment, 1: neutral, 2: contradiction}` |
| **`has_tokenizer_config`** | `true` (`model_max_length=512`) | **`false`** (missing in local HF cache) |
| **`effective_max_length`** | `512` (`max_pos=514`, `pad_id=1`) | `512` (`max_pos=512`, `pad_id=0`) |
| **Input Ordering** | `(premise=evidence.text, hypothesis=claim_text)` | Identical |
| **Runtime** | `CPUExecutionProvider`, `intra=4`, `inter=1`, `batch=8` | Identical |
| **Softmax** | Numerically stable `float64` softmax | Identical |
| **Token Lengths (min / med / mean / max)** | `43 / 92 / 97.2 / 186` | `39 / 82 / 86.8 / 173` |
| **Truncated Pairs** | **`0 / 65`** | **`0 / 65`** |
| **Failed Inferences** | **`0 / 65`** | **`0 / 65`** |

**MiniLM Parity Check vs. Saved `vdf005` Trace:**
- `max_abs_prob_diff = 0.000000`
- `label_mismatches = 0`
- Exact reproduction of `48.3%` (`29/60`) accuracy and `47.0%` Macro-F1.

---

## 2. Headline Metrics (`N = 60` Claims, Frozen Evidence)

### 2.1 Primary Comparison (`experimental_m1_6` + Existing Arithmetic & Guards)

| Metric | MiniLM (`vdf005` replay) | DeBERTa FP32 | Delta |
|---|---:|---:|---:|
| **Accuracy (`N = 60`)** | 48.3% (`29/60`) | **63.3% (`38/60`)** | **+15.0 pp (+9)** |
| **Macro-F1** | 47.0% | **61.7%** | **+14.7 pp** |
| **Weighted-F1** | 46.8% | **61.7%** | **+14.9 pp** |
| **`SUPPORTED` P / R / F1 (`n=21`)** | 100.0% / 23.8% / 38.5% | **100.0% / 28.6% / 44.4%** | +4.8 pp Rec / +5.9 pp F1 |
| **`CONTRADICTED` P / R / F1 (`n=21`)** | 80.0% / 38.1% / 51.6% | **88.2% / 71.4% / 79.0%** | **+33.3 pp Rec / +27.4 pp F1** |
| **`INSUFFICIENT_EVIDENCE` P / R / F1 (`n=18`)** | 35.6% / 88.9% / 50.8% | **46.0% / 94.4% / 61.8%** | +10.4 pp Prec / +5.5 pp Rec |
| **False-Supported Rate (FSR, `n=39`)** | 0.0% (`0/39`) | **0.0% (`0/39`)** | 0.0 pp |
| **False-Contradicted Rate (FCR, `n=39`)** | 5.1% (`2/39`) | **5.1% (`2/39`)** | 0.0 pp |
| **Correct Abstention (`n=18`)** | 88.9% (`16/18`) | **94.4% (`17/18`)** | +5.5 pp |
| **`INSUFFICIENT_EVIDENCE` Claim Freq.** | 75.0% (`45/60`) | **61.7% (`37/60`)** | -13.3 pp |
| **Pair-Level `neutral` Freq. (`n=65`)** | 61.5% (`40/65`) | **52.3% (`34/65`)** | -9.2 pp |
| **Pair-Level `entailment` / `contradiction`** | 11 / 14 (`16.9%` / `21.5%`) | **13 / 18 (`20.0%` / `27.7%`)** | +2 / +4 |

### 2.2 Sensitivity Modes (Diagnostic Only — No Threshold Changes Applied)

| Mode | MiniLM Acc / Macro-F1 / FSR / FCR | DeBERTa FP32 Acc / Macro-F1 / FSR / FCR |
|---|---|---|
| `experimental_m1_6` + arithmetic | 48.3% / 47.0% / 0.0% / 5.1% | **63.3% / 61.7% / 0.0% / 5.1%** |
| `experimental_m1_6` (no arithmetic) | 45.0% / 42.8% / 2.6% / 5.1% | **60.0% / 58.8% / 0.0% / 5.1%** |
| `legacy 0.50` (no arithmetic) | 46.7% / 44.4% / 2.6% / 10.3% | **61.7% / 60.3% / 0.0% / 5.1%** |
| 43 claims w/ evidence (`m1_6` + arith) | 37.2% / 38.4% / 0.0% / 9.1% | **58.1% / 54.4% / 0.0% / 9.1%** |

---

## 3. Confusion Matrices (`N = 60`, `experimental_m1_6` + Arithmetic)

Rows = Ground Truth, Columns = Predicted.

**MiniLM (`cross-encoder/nli-MiniLM2-L6-H768`)**

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| **`SUPPORTED`** | 5 | 0 | 16 | 21 |
| **`CONTRADICTED`** | 0 | 8 | 13 | 21 |
| **`INSUFFICIENT_EVIDENCE`** | 0 | 2 | 16 | 18 |
| **Total** | **5** | **10** | **45** | **60** |

**DeBERTa FP32 (`Xenova/DeBERTa-v3-base-mnli-fever-anli`)**

| Expected \ Predicted | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| **`SUPPORTED`** | 6 | 1 | 14 | 21 |
| **`CONTRADICTED`** | 0 | 15 | 6 | 21 |
| **`INSUFFICIENT_EVIDENCE`** | 0 | 1 | 17 | 18 |
| **Total** | **6** | **17** | **37** | **60** |

---

## 4. Deep Dive: Priority Failures & High-Confidence `NEUTRAL` Cases

### 4.1 Priority False Contradictions: `VM-I1` & `SB-I3`

| Claim | Ground Truth | MiniLM (Probs → Verdict) | DeBERTa FP32 (Probs → Verdict) | Outcome |
|---|---|---|---|---|
| **`SB-I3`** (2 windows, `"exceeded 82M"` vs. `"was 85.4M"`) | `INSUFFICIENT_EVIDENCE` | `C=0.825 / 0.817` → `CONTRADICTED` | **`N=0.989 / 0.986` (`C=0.005 / 0.007`) → `INSUFFICIENT_EVIDENCE`** | **Fixed** |
| **`VM-I1`** (`"CEO ... (Feb 26, 2026)"` vs. `"became CEO in 2021"`) | `INSUFFICIENT_EVIDENCE` | `C=0.957` → `CONTRADICTED` | `C=0.994` (`N=0.005`) → `CONTRADICTED` | **Still broken (more confident)** |

**Takeaway:** DeBERTa correctly handles one-sided numeric lower-bound consistency (`SB-I3`), eliminating the need for a special rule there in this test. However, **neither model** distinguishes a letter signature date from an executive appointment date (`VM-I1`), which requires either temporal/role guard logic or a stronger reasoning check.

### 4.2 Surprising Finding: Why `VM-S1..S5` Stayed `NEUTRAL` on BOTH Models

A core hypothesis in the audit was that DeBERTa would recover `VM-S1..S5` and `SB-S2` from MiniLM's high-confidence `NEUTRAL` (`N = 0.905..0.995`). **It did not** — DeBERTa scored **`N = 0.944..0.999`** on all six!

Inspecting the frozen evidence text reveals the exact cause: **missing document-level entity/subject binding (coreference)**, not weak NLI paraphrasing:
- **`VM-S1`:** Evidence says `"We also completed the acquisition..."`; claim says `"VerveMetrics Holdings Corp. completed..."` (`N=0.986 → 0.989`).
- **`VM-S2`:** Evidence says `"Overall GAAP gross margin improved..."`; claim says `"VerveMetrics' GAAP gross margin..."` (`N=0.905 → 0.997`).
- **`VM-S3`:** Evidence says `"No single customer accounted for more than 4.8% of total revenue..."`; claim says `"VerveMetrics' total revenue..."` (`N=0.995 → 0.999`).
- **`VM-S4`:** Evidence says `"the Board of Directors authorized..."`; claim says `"VerveMetrics' Board of Directors..."` (`N=0.985 → 0.997`).
- **`VM-S5`:** Evidence says `"Consolidated financial statements for FY2025..."`; claim says `"VerveMetrics' consolidated financial statements..."` (`N=0.993 → 0.998`).
- **`KR-P1[A0]`** confirms this cleanly: the window *with* `"Kestrel"` scores **`E=0.973` / `E=0.994`**, while the *same sentence* without `"Kestrel"` scores **`N=0.967` / `N=0.981`** on both models.
- **`SB-S2`:** Evidence omits `"expressed in E. coli BL21(DE3) cells"` from the kept windows (missing premise clause), so both models correctly return `neutral` (`N=0.914 → 0.944`).

### 4.3 Other Key Cases

| Claim | MiniLM | DeBERTa FP32 | Key Observation |
|---|---|---|---|
| **`KR-C1`** | `N=0.893` | **`C=0.992`** | Fixed (`EXCEPT` / ineligible clause). |
| **`KR-C2`** | `N=0.871` | **`C=0.919`** | Fixed (exempt from hybrid clause). |
| **`KR-C3`** | `N=0.778` | `N=0.831` | Still missed (`0% multiplier` vs. `partial multiplier`). |
| **`KR-C4`** | `C=0.693` (weak) | **`C=0.993`** | Fixed (crossed `0.75` cleanly). |
| **`VM-C3`** | `N=0.909` | **`C=0.998`** | Fixed (`no additional acquisitions`). |
| **`VM-C5`** | `N=0.615` (p1) | **`C=0.993`** (p1) | Fixed (p1 debt-reduction sentence). |
| **`VM-P2`** | `A0: E=0.483`, `A1: E=0.758` | **`A0: E=0.978`, `A1: C=0.814`** | Fixed **and** eliminated wrong-polarity entailment risk on reversed NRR direction. |
| **`SB-S1`** | `E=0.694` (weak) | **`E=0.968`** | Model **fixed** it, but claim still blocked by false `decomposition_limitation` flag. |
| **`SB-S3`** | `C=0.545, E=0.426` | **`E=0.932`** | Fixed! |
| **`SB-C2`** | `N=0.896` | **`C=0.751`** | Fixed (barely cleared `0.75` threshold). |
| **`SB-C4`** | `E=0.956` (wrong) | `C=0.506, E=0.420` | Right direction even without arithmetic override. |
| **`KR-P1[A1]`** | Vesting: `C=0.563`; Match: `C=0.577` | Vesting: `N=0.537, E=0.452`; **Match: `C=0.924`** | Fixed vesting window, but **new spurious contradiction** on adjacent non-vesting window flipped claim to `CONTRADICTED`. |
| **`VM-N2`** | `N=0.941` | `E=0.593` (guarded) | Wrong-class weak entailment caught by `entailment_guard`. |

---

## 5. Runtime & Memory Profile (Isolated Subprocesses, CPU)

| Metric | MiniLM FP32 | DeBERTa FP32 | Ratio / Delta |
|---|---:|---:|---:|
| ONNX file size | 313.43 MB | 704.35 MB | 2.25× |
| Session + tokenizer load | 1,774.7 ms | 5,237.1 ms | 2.95× |
| Total NLI time (65 pairs, batched) | 8,834.0 ms | 21,008.0 ms | 2.38× |
| Per-pair batched (mean / p50 / p95) | 135.9 / 131.6 / 214.2 ms | 323.2 / 309.5 / 503.2 ms | 2.38× |
| Per-pair unbatched (mean / p50 / p95) | 132.5 / 130.9 / 214.2 ms | 301.6 / 288.1 / 491.7 ms | 2.28× |
| Per-atomic call (mean / p50 / p95) | 196.3 / 145.8 / 460.1 ms | 466.9 / 330.9 / 1,046.7 ms | 2.38× |
| RSS before load → after load | 61.0 → 400.6 MB | 61.3 → 1,000.8 MB | +600.2 MB |
| Peak RSS (sampled) | **428.2 MB** | **1,043.4 MB** | **+615.2 MB (2.44×)** |

---

## 6. Recommended Next Steps (Outside EXP01 Scope)

1. **Full-pipeline evaluation of DeBERTa FP32** (do not integrate into production yet): ensure `tokenizer_config.json` is resolved for the pinned snapshot, and verify accuracy/FSR/FCR on an independent real-world PDF dev split (`REAL_WORLD_EVALUATION_PLAN.md`) alongside the 60-claim diagnostic benchmark.
2. **Test document-level entity/subject header injection** (separate controlled experiment): prepend document entity/title context (or resolve `"We"` / omitted company names) to recover `VM-S1..S5` (`+8.3 pp` ceiling on this benchmark alone) without degrading abstentions.
3. **Investigate false contradictions on adjacent windows (`KR-P1[A1]`) and temporal signature dates (`VM-I1`)** plus **false `decomposition_limitation` blocking (`SB-S1`)**.
4. **Proceed with Experiment 2 (structured PDF table extraction)** and **Experiment 3 (`KR-N2` bogus `1.0 > 642.0` arithmetic fix)** as planned.
