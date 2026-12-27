# VeriDoc Benchmark Results Index

Consolidated index of verified benchmark runs recorded in the repository and local archives. Runs with different scopes, hardware setups, or code states are **never** silently compared as identical baselines.

---

## 1. End-to-End Diagnostic Benchmarks (`N = 60`, Synthetic Corpus)

All runs below use `benchmark_claims.json` (SHA-256 `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`).

| Run Date | Label / Commit | Code State | Accuracy | Macro-F1 | FSR (`n=39`) | FCR (`n=39`) | Abstention (`n=18`) | Mean / P95 Latency | Notes / Compatibility |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| 2026-12-22 | Recovery snapshot (`722cf74` + dirty) | Pre-relevance-gate | 28.3% (`17/60`) | 24.9% | 2.6% (`1/39`) | 51.3% (`20/39`) | 44.4% (`8/18`) | 8,365.4 / 14,209.4 ms | Historical archive (`raw_results_canonical.json`); polluted Qdrant + uncommitted edits. **Incompatible** with `b8d1847`. |
| 2026-12-27 | `baseline` (`b8d1847`) | Clean baseline | 46.7% (`28/60`) | 44.6% | 0.0% (`0/39`) | 10.3% (`4/39`) | 88.9% (`16/18`) | 2,660.6 / 3,261.8 ms | See [BASELINE_REPORT.md](BASELINE_REPORT.md). RSS not captured. |
| 2026-12-27 | `after_fix` (`b8d1847` + `ADR-007`) | Same-window arithmetic fix | **48.3% (`29/60`)** | **46.5%** | 0.0% (`0/39`) | 10.3% (`4/39`) | 88.9% (`16/18`) | 2,627.1 / 4,608.6 ms | See [REGRESSION_HISTORY.md](REGRESSION_HISTORY.md). Peak RSS: `637.14 MiB`. |

---

## 2. Isolated Model-Level NLI Smoke & Performance Runs (2026-12-12)

Source files: `benchmarks/results/nli/minilm.json` and `benchmarks/results/nli/deberta.json` (CPU float32, 8 intra-op threads, 3 warm-ups, 20 single-pair repeats, **no labelled quality dataset**).

| Candidate | Pinned Revision | p50 Latency | p95 Latency | Peak RSS | Labelled Accuracy |
|---|---|---:|---:|---:|---|
| `cross-encoder/nli-MiniLM2-L6-H768` | `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d` | 106.79 ms | 137.35 ms | 669.62 MB | Pending (`dataset: null`) |
| `cross-encoder/nli-deberta-v3-small` | `fa2804872c3b4bd748f38c0185cc85775361e735` | 390.56 ms | 465.24 ms | 1,187.65 MB | Pending (`dataset: null`) |

> **Verification note on `85.22%` model-level accuracy:** External notes reference an `85.22%` MiniLM model-level NLI benchmark score. That figure was **not** located in the inspected repository result files (`benchmarks/results/nli/minilm.json` explicitly reports `"status": "pending_dataset"` and `"metrics": null`). Until its raw artifact is committed or re-generated, treat `85.22%` as **unverified / previously reported** and do not cite it as equivalent to VeriDoc end-to-end accuracy (`48.3%` on the 60-claim diagnostic benchmark).

---

## 3. Source Artifacts (Local / Archived)

- `benchmarks/archives/2026-12-22_60claim_recovery/benchmark_reconstruction_report.md` (local archive)
- `benchmarks/results/2026-12-27_debugging_sprint/SPRINT_REPORT.md` (local)
- `benchmarks/results/2026-12-27_debugging_sprint/baseline_summary.json` (local)
- `benchmarks/results/2026-12-27_debugging_sprint/after_fix_summary.json` (local)
- `benchmarks/results/nli/minilm.json` (local)
- `benchmarks/results/nli/deberta.json` (local)
