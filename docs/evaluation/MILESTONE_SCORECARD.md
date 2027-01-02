# VeriDoc Engineering Milestone Scorecard

Canonical tracker for the **CI Reliability → Retrieval Performance → Evidence Intelligence** roadmap.  
Every entry links to verified aggregate artifacts and exact denominators. Different benchmarks (`vm_p1_relevance_real_v1` `n=32`, synthetic `n=60`, model-only NLI) are never mixed.

| Milestone ID | Problem Statement | Baseline SHA | Candidate SHA | Dataset & Manifest Hash | Model & Revision | Config | Tests (P/S/F) | Acc / Macro-F1 | False SUP / CON | R@5 / MRR@5 | Relevance Retention | p50 / p95 Latency | Peak RSS | Regression Summary | GH Actions | Decision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **M0** | Issuer-context unit tests depended on private gitignored SEC manifest, breaking Ubuntu CI (`run 53192321134`) | `e92ae7df` | `7b703723` | Synthetic `tmp_path` fixture (no private dataset) | N/A (unit tests) | Python `3.11.9`, `-O` checked | Win: `984/8/0` (2 warn); Ubuntu: green (5 symlink pass, 3 ONNX opt-in skip) | N/A | N/A | N/A | N/A | N/A | N/A | Zero regressions; `pdf_extractor.py` SHA unchanged; missing-dataset & SHA checks hardened | [Run 53247823554](https://github.com/itsriddhima/VeriDoc/actions/runs/53247823554): **success** | **Promoted** |
| **M1 (DeBERTa)** | Freeze reproducible clean-HEAD real-SEC baseline comparable to historical `e2c_contradiction_guard_v2` | `7bd831e6` *(hist)* | `7b703723` *(baseline)* | `vm_p1_relevance_real_v1` v1.0.0 (`59cb56b9...`, `n=32`) | `Xenova/DeBERTa-v3-base-mnli-fever-anli` (`72a1ce83...`) | `experimental_m1_6`, issuer_ctx=ON, overlap_res=ON | N/A (baseline run) | `53.12%` (`17/32`) / `52.63%` | `0/16` (`0.0%`) / `1/24` (`4.17%`) | `79.17%` (`19/24`) / `0.5458` | Gold win: `21/27` (`77.78%`); Irrel accept: `60/690` (`8.70%`); Irrel share: `60/81` (`74.07%`) | `3,138.4` / `8,322.6 ms` *(1 Ollama stall)* | `1,296.3 MiB` | Top-5 retrieval `32/32` match; `RW-FTNT-01` regressed `INSUF → CON` due to `4f8093f` issuer norm admitting pg 8 window | `7b703723` green | **Frozen baseline** |
| **M1 (MiniLM)** | Freeze reproducible clean-HEAD baseline for unmodified production defaults | `7b703723` *(baseline)* | `7b703723` *(baseline)* | `vm_p1_relevance_real_v1` v1.0.0 (`59cb56b9...`, `n=32`) | `cross-encoder/nli-MiniLM2-L6-H768` (`b95119ce...`) | `experimental_m1_6`, issuer_ctx=OFF, overlap_res=OFF | N/A (baseline run) | `40.62%` (`13/32`) / `39.10%` | `0/16` (`0.0%`) / `0/24` (`0.0%`) | `79.17%` (`19/24`) / `0.5458` | Gold win: `16/31` (`51.61%`); Irrel accept: `34/697` (`4.88%`); Irrel share: `34/50` (`68.00%`) | `2,972.6` / `3,410.5 ms` *(1 Ollama stall)* | `714.3 MiB` | Baseline established; `19/24` incorrect abstentions; 0 false positives | `7b703723` green | **Frozen baseline** |

---

## Companion Machine-Readable Files

- [BASELINE_PROTOCOL.md](BASELINE_PROTOCOL.md) — Measurement and reporting protocol.
- [BASELINE_REPORT_M1_7b70372.md](BASELINE_REPORT_M1_7b70372.md) — Full Milestone 1 baseline analysis.
- [m1_baseline_metrics.json](m1_baseline_metrics.json) — Aggregate classification, retrieval, relevance, and latency metrics.
- [m1_baseline_manifest.json](m1_baseline_manifest.json) — Environment, model, dataset hash, and isolation metadata.
