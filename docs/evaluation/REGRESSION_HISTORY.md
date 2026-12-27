# VeriDoc Regression History

Chronological record of evaluated changes to VeriDoc's verification quality. Every entry uses verified JSON outputs and discloses denominators, percentage-point (`pp`) deltas, and regressions.

---

## Change `CHG-001`: Same-Window Deterministic Arithmetic Precedence (`VD-F001`)

- **Date:** 2026-12-27
- **Base Commit SHA:** `b8d18475539deaa3773f36be373e62492baaa887` (`baseline-b8d1847`; code fix currently uncommitted in working tree)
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
- **Final decision:** **Keep** (pending commit of code + regression tests separately from docs).
