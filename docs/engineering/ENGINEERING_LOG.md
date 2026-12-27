# VeriDoc Engineering Log (Post-Audit)

> For earlier chronological entries (5 December – 13 December 2026), see [docs/engineering-log.md](../engineering-log.md). This log continues from the 27 December 2026 root-cause debugging sprint without duplicating prior history.

## Status Terminology

Each entry distinguishes evidence levels explicitly:

- **Planned** — Designed or scoped; no code written.
- **Implemented** — Code exists in repository/working tree.
- **Unit tested** — Covered by passing unit tests.
- **Integration tested** — Verified across multiple components/services.
- **Live API verified** — Verified against running HTTP endpoints.
- **Independently evaluated** — Evaluated on a held-out, independently annotated dataset.
- **Production validated** — Validated under real user traffic and operational monitoring.

---

## 2026-12-27: Documentation, Failure Registry & Transparency System

- **Objective:** Build an evidence-based engineering documentation system inside the repository grounded in verified code, diffs, tests, and benchmark outputs.
- **Starting commit:** `b8d18475539deaa3773f36be373e62492baaa887` (`baseline-b8d1847`, branch `main`).
- **Work performed:**
  - Audited Git state, remotes, tags, existing ADRs (`ADR-001`–`ADR-006`), `docs/engineering-log.md`, and `benchmarks/results/2026-12-27_debugging_sprint/`.
  - Preserved all pre-existing dirty/untracked experimental files untouched.
  - Created `docs/architecture/ARCHITECTURE.md` and `docs/architecture/decisions/ADR-007-arithmetic-precedence.md` (numbered `007` to avoid overwriting existing `ADR-001-product-identity.md`).
  - Created `docs/engineering/FAILURE_ANALYSIS.md`, `KNOWN_LIMITATIONS.md`, and this log.
  - Created `docs/evaluation/EVALUATION_METHODOLOGY.md`, `BASELINE_REPORT.md`, `REGRESSION_HISTORY.md`, and `BENCHMARK_RESULTS.md`.
  - Updated `README.md` and `docs/architecture/README.md` with concise summaries and relative cross-links.
- **Components modified:** Documentation only (`README.md`, `docs/`). No application code changed.
- **Tests executed:** Re-ran targeted tests `backend/tests/test_arithmetic_precedence.py` and `backend/tests/test_verification_pipeline.py` → **44 passed, 0 failed, 2 deprecation warnings** (`8.20s`).
- **Status:** Implemented (documentation); Unit tested (targeted arithmetic/pipeline tests).
- **Decisions:** Qualified `85.22%` MiniLM model-level figure as *not located in inspected repository artifacts* rather than presenting it as verified. Kept all benchmark runs separated by dataset/compatibility.
- **Remaining issues:** Pre-existing working-tree code changes (`pdf_extractor.py`, `verification_pipeline.py`, `bm25.py`, `test_arithmetic_precedence.py`) remain uncommitted and separate from the documentation commit.
- **Next technical action:** Review and commit the `VD-F001` code fix + regression tests separately, then benchmark a stronger NLI model and hybrid BM25+dense RRF retrieval.

---

## 2026-12-27: Root-Cause Debugging Sprint & Arithmetic Precedence Fix

- **Objective:** Establish an unmodified baseline on `b8d1847` (`N = 60`), trace all failures to their earliest pipeline stage, and implement one high-impact, low-risk fix with regression tests.
- **Starting commit:** `b8d18475539deaa3773f36be373e62492baaa887` (`baseline-b8d1847`).
- **Work performed:**
  - Created local recovery checkpoint under `benchmarks/archives/2026-12-27_debugging_sprint_checkpoint/`.
  - Ran unmodified baseline via `run_sprint_eval.py --label baseline` (60/60 pipeline success, 28/60 correct, 32 failures traced in `failures_trace.txt`).
  - Diagnosed chunk-level dense retrieval recall (`check_retrieval_recall.py`), relevance filtering (`diagnose_relevance.py`), and hybrid RRF simulation (`sim_hybrid.py`).
  - Implemented same-window arithmetic contradiction precedence in [verification_pipeline.py](../../backend/app/services/verification_pipeline.py#L249-L302) (`_combine_with_arithmetic`).
  - Added 5 regression tests in [test_arithmetic_precedence.py](../../backend/tests/test_arithmetic_precedence.py).
  - Re-ran evaluation via `run_sprint_eval.py --label after_fix`.
- **Components modified:** `backend/app/services/verification_pipeline.py` (modified, uncommitted), `backend/tests/test_arithmetic_precedence.py` (untracked).
- **Tests executed:** `44/44` targeted tests passed (`5` new + `39` existing in `test_verification_pipeline.py`).
- **Results:** Accuracy `46.7%` → `48.3%` (+1 claim: `SB-C4`, +1.7 pp); Macro-F1 `44.6%` → `46.5%` (+1.9 pp); 0 newly broken claims; false `SUPPORTED` `0.0%`; false `CONTRADICTED` `10.3%`; P95 latency `3,261.8 ms` → `4,608.6 ms` (see [REGRESSION_HISTORY.md](../evaluation/REGRESSION_HISTORY.md)).
- **Status:** Implemented & Unit tested (in working tree; **not** committed, **not** independently evaluated, **not** production validated).
- **Decisions:** Documented in [ADR-007](../architecture/decisions/ADR-007-arithmetic-precedence.md). Deferred hybrid retrieval and relevance-gate tuning pending dedicated ablations.
- **Remaining issues:** 31/60 diagnostic failures remain (NLI model: 13, relevance filtering/tables: 6, dense retrieval: 4, windowing: 3, extraction: 2, decomposition: 2, decomposed sub-claim retrieval: 1).
- **Next technical action:** Benchmark stronger FEVER/ANLI-trained NLI model head-to-head against MiniLM, and evaluate hybrid BM25+dense RRF retrieval.
- **Source artifact:** `benchmarks/results/2026-12-27_debugging_sprint/SPRINT_REPORT.md` (local-only artifact).
