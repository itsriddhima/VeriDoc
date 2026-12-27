# VeriDoc Failure Analysis & Registry

This document is the centralized, append-only registry of meaningful VeriDoc engineering failures. Resolved failures are never deleted; they remain traceable from discovery through verification.

---

## Status Vocabulary

| Status | Meaning |
|---|---|
| `Open` | Observed failure; fix not implemented |
| `Investigating` | Actively collecting traces or designing fix |
| `Fixed` | Code change implemented in working tree or branch |
| `Verified` | Fix verified by regression tests and benchmark re-evaluation |
| `Won't Fix` | Accepted trade-off documented with rationale |

---

## Registry Summary

| Failure ID | Title | Component | Severity | Status | Related ADR / Regression |
|---|---|---|---|---|---|
| [VD-F001](#vd-f001-arithmetic-contradiction-overridden-by-nli-entailment) | Arithmetic contradiction overridden by same-window NLI entailment | `verification_pipeline.py` (`_combine_with_arithmetic`) | High | **Verified** (`dc5c181`) | [ADR-007](../architecture/decisions/ADR-007-arithmetic-precedence.md), [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md) |
| [VD-F002](#vd-f002-relevant-evidence-rejected-by-relevance-filtering) | Relevant evidence rejected by relevance filtering (and irrelevant windows kept) | `claim_relevance.py` | High | **Verified** *(partial — multi-row tables remain)* (`6b5d790`) | [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md#change-chg-002-idf-weighted-anchor-coverage--strict-subset-window-focusing-vd-f002) |
| [VD-F003](#vd-f003-dense-retrieval-misses-relevant-chunks) | Dense-only retrieval misses relevant chunks recovered by BM25 | `evidence_retrieval.py` / `vector_store.py` | Medium | **Verified** (`a756697`) | [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md#change-chg-003-hybrid-bm25--dense-reciprocal-rank-fusion-vd-f003) |
| [VD-F004](#vd-f004-incorrect-contradiction-predictions) | False contradiction predictions across unrelated and bounded-evidence windows | `claim_relevance.py` + `nli_provider.py` | High | **Investigating** *(2/4 fixed via `6b5d790`; 2 NLI errors remain)* | [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md) |
| [VD-F005](#vd-f005-compound-claim-verification-weaknesses) | Compound claim decomposition and coverage failures | `claim_decomposer.py` + `evidence_retrieval.py` | Medium | **Verified** *(partial — `4/6` split)* (`bd584d6`) | [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md#change-chg-004-conservative-antecedent-resolution-in-compound-claims-vd-f005) |

---

## VD-F001: Arithmetic contradiction overridden by NLI entailment

| Field | Value |
|---|---|
| **Failure ID** | `VD-F001` |
| **Title** | Arithmetic contradiction overridden by same-window NLI entailment |
| **Date discovered** | 2026-12-27 (originally noted as `SB-C4` NLI failure in 2026-12-22 archive) |
| **Affected component** | Stage 8/9: Verdict aggregation (`backend/app/services/verification_pipeline.py`, `_combine_with_arithmetic`) |
| **Severity** | High |
| **Status** | **Verified** (fix implemented in working tree, uncommitted over `b8d1847`) |
| **Expected behavior** | Deterministic proof that `1.18 < 1.04` is false should yield `CONTRADICTED` (`ARITHMETIC_CONTRADICTION`) when the only decisive NLI entailment originates from that same grounded window. |
| **Actual behavior** | `SB-C4` was downgraded to `INSUFFICIENT_EVIDENCE` (`CONFLICTING_EVIDENCE`) because MiniLM NLI returned `entailment = 0.956` on the exact same window (`win1_b20f327baf4a0ebf3b8ba153`). |
| **Reproduction** | Run `run_sprint_eval.py --label baseline` on `b8d1847` (local artifact) or invoke `_combine_with_arithmetic` without window-provenance checks; unit test reproduced in [test_arithmetic_precedence.py](../../backend/tests/test_arithmetic_precedence.py#L103-L129). |
| **Root cause** | `_combine_with_arithmetic` lacked `observations` and `policy` parameters and treated any disagreement between `ArithmeticFinding` and NLI outcome as an unresolved conflict, regardless of whether both referred to the same `window_id`. |
| **Impact** | Suppressed mathematically provable contradictions, depressing contradiction recall (`33.3%` baseline → `38.1%` after fix). |
| **Proposed correction** | Give arithmetic `CONTRADICTED` precedence over NLI `SUPPORTED` only when all decisive entailment observations share `finding.window_id`. |
| **Implemented correction** | Modified `_combine_with_arithmetic` in [verification_pipeline.py](../../backend/app/services/verification_pipeline.py#L249-L302) and updated its call site at [lines 658–664](../../backend/app/services/verification_pipeline.py#L658-L664). Guardrails preserve existing conflicts, multi-window disagreements, and asymmetric safety (arithmetic `SUPPORTED` never overrides NLI `CONTRADICTED`). |
| **Regression coverage** | 5 new unit tests in [test_arithmetic_precedence.py](../../backend/tests/test_arithmetic_precedence.py); 44/44 targeted tests passed (2026-12-27) including `test_verification_pipeline.py`. |
| **Evidence** | Local sprint artifacts: `benchmarks/results/2026-12-27_debugging_sprint/failures_trace.txt` (lines 319–328), `baseline_summary.json`, `after_fix_summary.json`, `SPRINT_REPORT.md`. |
| **Related commit** | Uncommitted working-tree modification over `b8d18475539deaa3773f36be373e62492baaa887`. |

---

## VD-F002: Relevant evidence rejected by relevance filtering

| Field | Value |
|---|---|
| **Failure ID** | `VD-F002` |
| **Title** | Relevant evidence rejected by relevance filtering (and irrelevant windows retained) |
| **Date discovered** | 2026-12-27 |
| **Affected component** | Stage 6: Relevance filtering (`backend/app/services/claim_relevance.py`) |
| **Severity** | High |
| **Status** | **Open** (deferred pending calibrated ablation) |
| **Expected behavior** | All expected relevant evidence pages that appear in retrieval candidates should survive relevance gating without admitting unrelated pages. |
| **Actual behavior** | In the 2026-12-27 baseline (`N = 60`), **51/51** (`100.0%`) claims with an expected page retrieved that page in candidate retrieval, but only **39/51** (`76.5%`) retained that page after relevance gating (12 dropped). Simultaneously, **30/92** (`32.6%`) kept windows sent to NLI were irrelevant. |
| **Reproduction** | Run local diagnostic script `benchmarks/results/2026-12-27_debugging_sprint/diagnose_relevance.py` against `baseline_predictions.json`. |
| **Root cause** | Two verified mechanisms observed in `failures_trace.txt` and `SPRINT_REPORT.md`: (1) **Single-row table coverage failure:** multi-row numerical/table claims (`KR-N1`, `VM-N1`, `SB-N1`, `SB-N2`) cannot reach the `>= 50%` term coverage threshold from an individual table row window (e.g., `KR-N1` returned `cand=25, rel=0, rej=25`); (2) **Over-weighted entity tokens:** document-level entity names (e.g., `vervemetric` in `VM-S3`) allowed unrelated pages with `cov=0.50` to pass gating and reach NLI. Also compounded by `VD-F003` (4 claims where the target *chunk* was missed by dense retrieval even though its page appeared in candidates). |
| **Impact** | Directly drove 6 primary baseline failures (`VM-S3`, `SB-S3`, `KR-N1`, `VM-N1`, `SB-N1`, `SB-N2`), including 2 of the 4 false contradiction verdicts (`VM-S3`, `SB-S3`). |
| **Proposed correction** | Introduce document-frequency / entity-weight calibration and table-aware multi-row context preservation; evaluate with an ablation that tracks contradiction recall (specifically protecting genuine contradictions like `SB-C3`, which passes at `cov=0.526`). |
| **Implemented correction** | None yet. |
| **Regression coverage** | None specific to multi-row table coverage or entity-weight calibration yet. |
| **Evidence** | Local sprint artifacts: `baseline_summary.json` (`expected_page_in_candidates=51`, `expected_page_in_kept_nli=39`, `irrelevant_kept_windows_nli=30/92`), `failures_trace.txt` (`KR-N1`, `VM-N1`, `SB-N1`, `VM-S3`, `SB-S3`), `SPRINT_REPORT.md` §3–4. |
| **Related commit** | Baseline observed at `b8d18475539deaa3773f36be373e62492baaa887`. |

---

## VD-F003: Dense retrieval misses relevant chunks

| Field | Value |
|---|---|
| **Failure ID** | `VD-F003` |
| **Title** | Dense-only retrieval misses relevant chunks recovered by BM25 |
| **Date discovered** | 2026-12-27 |
| **Affected component** | Stage 4: Evidence retrieval (`backend/app/services/evidence_retrieval.py`, `backend/app/services/vector_store.py`) |
| **Severity** | Medium |
| **Status** | **Open** (experimental `bm25.py` exists untracked; hybrid retrieval **not** integrated into pipeline) |
| **Expected behavior** | The exact target chunk containing the ground-truth evidence should rank inside `top_k=5` for retrieval. |
| **Actual behavior** | Page-level recall appeared to be `51/51` (`100%`), masking **4 chunk-level dense top-5 misses** verified via `check_retrieval_recall.py`: `VM-S4` (dense rank 6/13), `VM-C3` (rank 7/13), `VM-P1` (rank 11/13), and `KR-P2` (rank 10/24). BM25 ranked those target chunks `#1`, `#1`, `#1`, and `#3` respectively. |
| **Reproduction** | Run local diagnostic script `benchmarks/results/2026-12-27_debugging_sprint/check_retrieval_recall.py` against Qdrant and `baseline_predictions.json`. |
| **Root cause** | Production retrieval uses dense-only cosine similarity (`nomic-embed-text`, `top_k=5`). Exact dates, numbers, and rare lexical phrases (e.g., `"november 12, 2025"`, `"no additional acquisitions"`) are under-weighted relative to semantically similar neighboring chunks on the same page. |
| **Impact** | Prevents target evidence from ever entering windowing or relevance gating for 4 baseline failures (`VM-S4`, `VM-C3`, `VM-P1`, `KR-P2`). Note: simulation (`sim_hybrid.py`) showed that even when RRF recovers `VM-S4`, `VM-C3`, and `VM-P1`, MiniLM NLI still returned `neutral` (`0.985` / `0.909`) on `VM-S4` and `VM-C3`, and `VM-P1` remained blocked by `decomposition_limitation`. |
| **Proposed correction** | Integrate BM25 + dense Reciprocal Rank Fusion (RRF) behind a configurable flag and run a controlled benchmark alongside a stronger NLI model. |
| **Implemented correction** | Experimental helper `backend/app/services/bm25.py` exists untracked in the working tree. **Not** integrated into `EvidenceRetrievalService` or `VerificationPipelineService`. No controlled end-to-end hybrid benchmark has been run. |
| **Regression coverage** | None integrated yet. |
| **Evidence** | Local sprint artifacts: `check_retrieval_recall.py`, `sim_hybrid.py`, `SPRINT_REPORT.md` §3–4. |
| **Related commit** | Baseline observed at `b8d18475539deaa3773f36be373e62492baaa887`. |

---

## VD-F004: Incorrect contradiction predictions

| Field | Value |
|---|---|
| **Failure ID** | `VD-F004` |
| **Title** | False contradiction predictions on supported and insufficient-evidence claims |
| **Date discovered** | 2026-12-27 (also observed heavily at 51.3% FCR in 2026-12-22 archive) |
| **Affected component** | Mixed: Relevance filtering (`claim_relevance.py`) and NLI inference (`nli_provider.py`) |
| **Severity** | High |
| **Status** | **Open** |
| **Expected behavior** | Only genuinely contradicted claims should receive `CONTRADICTED`. Supported or ungrounded claims should not be marked contradicted. |
| **Actual behavior** | In both `baseline` and `after_fix` runs, **4 of 39** non-contradicted claims (`10.3%` False Contradiction Rate) were predicted `CONTRADICTED`: **2 `SUPPORTED`** (`VM-S3`, `SB-S3`) and **2 `INSUFFICIENT_EVIDENCE`** (`VM-I1`, `SB-I3`). |
| **Reproduction** | Inspect `failures_trace.txt` entries for `VM-S3`, `SB-S3`, `VM-I1`, and `SB-I3` (local artifact). |
| **Root cause** | Verified distinct causes per claim — **not** a single aggregation bug: (1) **`VM-S3` (Relevance filtering):** Entity token `vervemetric` admitted unrelated pg 1/3 windows at `cov=0.50`, triggering false contradictions (`C=0.783`, `0.959`, `0.966`) while the exact pg 6 premise returned `neutral` (`0.994`); (2) **`SB-S3` (Windowing / Relevance + NLI):** Adjacent t-test sentence merged with HPLC header triggered `C=0.809` even though the exact pg 3 premise was kept (`cov=0.967`, `C=0.545`, `E=0.426`); (3) **`VM-I1` (NLI misclassification):** Clean pg 1 premise naming CEO without a start date triggered `C=0.957` against claim `"became CEO in 2021"`; (4) **`SB-I3` (NLI numerical-bound misclassification):** Clean pg 1 premise `"exceeded 82 million metric tons"` triggered `C=0.817` against claim `"was 85.4 million metric tons"` (logically consistent, should be `INSUFFICIENT_EVIDENCE`). |
| **Impact** | Erodes user trust via false refutations (`CONTRADICTED` precision is `66.7%` after the `VD-F001` fix, vs. `100.0%` for `SUPPORTED`). |
| **Proposed correction** | Address separately: (a) entity-weight/window-focus cleanup in `claim_relevance.py` and `evidence_windowing.py` for `VM-S3`/`SB-S3`; (b) benchmark stronger/FEVER-trained NLI models for `VM-I1` and numerical-bound reasoning for `SB-I3`. |
| **Implemented correction** | None yet. |
| **Regression coverage** | None yet. |
| **Evidence** | Local sprint artifacts: `failures_trace.txt` lines 129–142 (`VM-S3`), 197–206 (`VM-I1`), 277–288 (`SB-S3`), 330–340 (`SB-I3`); `baseline_summary.json` & `after_fix_summary.json` (`false_contradicted_count=4/39`). |
| **Related commit** | Baseline observed at `b8d18475539deaa3773f36be373e62492baaa887`. |

---

## VD-F005: Compound claim verification weaknesses

| Field | Value |
|---|---|
| **Failure ID** | `VD-F005` |
| **Title** | Compound claim decomposition and sub-claim evidence coverage weaknesses |
| **Date discovered** | 2026-12-27 (also observed in 2026-12-22 archive) |
| **Affected component** | Stage 3 (`claim_decomposer.py`) and Stage 4 (`evidence_retrieval.py`) |
| **Severity** | Medium |
| **Status** | **Open** |
| **Expected behavior** | Multi-clause factual claims should be split into atomic sub-claims, each retrieving its own target evidence and aggregating safely. |
| **Actual behavior** | Compound decomposition succeeded on only **1/6 (`16.7%`)** compound benchmark claims (`SB-P2` was decomposed; `KR-P1`, `KR-P2`, `VM-P1`, `VM-P2` were not). In `KR-P1`, `VM-P1`, and `VM-P2`, `decomposition_limitation` blocked verification and forced `INSUFFICIENT_EVIDENCE`. In `SB-P2`, decomposition succeeded (`decomp=True`), but sub-claim `A0` (`250 rpm`) failed to retrieve relevant evidence (`cand=26, rel=0`) while `A1` (`11.2 hours`) reached only `WEAK_CONTRADICTION_ONLY` (`C=0.636`). |
| **Reproduction** | Inspect `failures_trace.txt` entries for `KR-P1`, `KR-P2`, `VM-P1`, `VM-P2`, and `SB-P2` (local artifact). |
| **Root cause** | Distinct failure modes verified in traces: (1) **Incomplete decomposition (`KR-P1`, `VM-P2`, `VM-P1`, `KR-P2`):** the deterministic comma-plus-"and" decomposer cannot reliably split sentences with shared subjects, nested clauses, or cross-page facts, so it emits `decomposition_limitation` and falls back to whole-sentence evaluation; (2) **Sub-claim retrieval / NLI failure after valid split (`SB-P2`):** even when split cleanly into `A0` and `A1`, `A0` retrieved the wrong page (pg 3 instead of pg 2) and `A1` scored below the contradiction threshold (`0.75`). |
| **Impact** | Prevents verifying multi-fact sentences (4/60 primary/compound failures plus `VM-S5`/`SB-S1`/`SB-S2` also carrying `decomposition_limitation` warnings in traces). |
| **Proposed correction** | Expand deterministic clause splitting carefully with unit tests, and pair with hybrid retrieval (`VD-F003`) and stronger NLI so decomposed sub-claims retrieve their own target pages. |
| **Implemented correction** | None yet. |
| **Regression coverage** | Existing narrow tests in `backend/tests/test_claim_decomposer.py` do not cover these multi-clause cases. |
| **Evidence** | Local sprint artifacts: `baseline_summary.json` (`compound_decomposition.success=1/6`), `failures_trace.txt` lines 84–104 (`KR-P1`, `KR-P2`), 229–250 (`VM-P1`, `VM-P2`), 364–384 (`SB-P2`). |
| **Related commit** | Baseline observed at `b8d18475539deaa3773f36be373e62492baaa887`. |
