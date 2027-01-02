# VeriDoc Stage-Level Retrieval & Pipeline Profiling Report (Milestone 2)

- **Git SHA profiled:** `812b7a0a70d84ff388c17e5a8c6b6d61088d8407` (clean working tree, zero production code changes)
- **Protected `pdf_extractor.py` SHA-256:** `67d978c1a87e3654d2b9ff06d1149fc304dd7443fedcdeb70fb227aefc3dcfeb` (verified unchanged)
- **Dataset:** `vm_p1_relevance_real_v1` (`n = 32` claims, `3,294` chunks across 4 SEC filings, manifest SHA-256 `59cb56b9a926df5657f010c060647e63ffccdf389283995b5f77c3dc73678b99`)
- **Model:** `Xenova/DeBERTa-v3-base-mnli-fever-anli` (`72a1ce83a0144efaf828b3c3844320a61197a53d`), `issuer_context=true`, `overlap_conflict_resolution=true`
- **Repetitions:** 1 warm-up pass (excluded) + **5 measured repetitions** (`n = 160` claim executions per mode) + **10 samples/mode** `httpx.Client` micro-probe + **1 separate pass** legacy harness overhead
- **Profiler script:** [profile_retrieval_pipeline.py](../../benchmarks/scripts/profile_retrieval_pipeline.py)
- **Machine-readable output:** [m2_retrieval_profile.json](m2_retrieval_profile.json)
- **Hardware / OS:** Windows 11, Python `3.11.9`, 13th Gen Intel Core i5-13420H (8 physical / 12 logical cores), `15.67 GiB` RAM, isolated scratch Qdrant copy.

> **Behavioral neutrality:** Milestone 2 performs **zero** ranking, retrieval, relevance, NLI, threshold, or verdict changes. All timings wrap unmodified production callables via non-invasive monkey-patching in the profiler script.

---

## 1. Stage-Level Timing Tables (`n = 160` Claim Executions per Mode)

### Mode B — Uncached End-to-End Pipeline (Real Ollama HTTP per Claim)

| Stage | Sum (s) | Share of Pipeline Sum | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) | Stdev (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pipeline wall (total)** | 1,014.06 | 100.00% | 6,337.85 | **5,163.17** | **13,399.41** | 3,187.31 | 22,798.31 | 3,352.76 |
| **Retrieval (total)** | 762.94 | **75.24%** | 4,768.38 | **4,499.90** | **7,177.19** | 3,114.69 | 8,992.68 | 1,438.32 |
| — Embedding HTTP (`Ollama`) | 474.61 | **46.80%** | 2,966.28 | **2,803.58** | **3,679.95** | 2,373.86 | 4,195.62 | 527.77 |
| — Qdrant full-source scroll | 173.86 | **17.14%** | 1,086.61 | **907.93** | **2,257.79** | 395.15 | 3,534.31 | 655.52 |
| — BM25 index build (total) | 70.28 | **6.93%** | 439.28 | **375.85** | **859.37** | 152.87 | 1,299.15 | 239.16 |
| &nbsp;&nbsp;&nbsp;↳ BM25 tokenization | 63.32 | *6.24%* | 395.76 | *338.24* | *786.49* | 137.45 | 1,135.82 | 213.44 |
| &nbsp;&nbsp;&nbsp;↳ BM25 TF/IDF struct | 6.96 | *0.69%* | 43.52 | *36.51* | *89.10* | 14.38 | 163.33 | 26.62 |
| — Qdrant vector search | 42.70 | 4.21% | 266.89 | 203.26 | 519.37 | 113.27 | 706.33 | 150.29 |
| — BM25 query scoring | 1.07 | 0.11% | 6.71 | 5.13 | 15.44 | 1.56 | 23.27 | 4.51 |
| — RRF fusion | 0.005 | <0.01% | 0.03 | 0.03 | 0.06 | 0.01 | 0.10 | 0.02 |
| Claim extraction & decomp | 0.034 | <0.01% | 0.21 | 0.12 | 0.69 | 0.02 | 1.45 | 0.24 |
| Windowing (`window_2`) | 0.96 | 0.09% | 5.98 | 5.03 | 14.18 | 1.52 | 25.47 | 4.13 |
| Relevance filtering | 3.12 | 0.31% | 19.52 | 14.13 | 51.29 | 2.40 | 104.50 | 16.83 |
| NLI primary (`DeBERTa FP32`) | 244.62 | 24.12% | 1,528.87 | 676.30 | 6,324.75 | 0.00 | 16,483.13 | 2,527.87 |
| NLI overlap resolution | 1.77 | 0.17% | 11.08 | 0.00 | 0.00 | 0.00 | 1,052.00 | 87.49 |
| Verdict aggregation | 0.13 | 0.01% | 0.81 | 0.50 | 2.19 | 0.02 | 6.76 | 0.98 |
| Guards & bookkeeping | 0.44 | 0.04% | 2.74 | 1.01 | 7.90 | 0.15 | 27.32 | 4.42 |

### Mode A — Cached-Embedding Pipeline (Isolates Local CPU & Qdrant I/O)

| Stage | Sum (s) | Mean (ms) | p50 (ms) | p95 (ms) | Min (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Pipeline wall (total) | 867.49 | 5,421.83 | **3,888.62** | **14,559.75** | 685.31 | 22,882.58 |
| Retrieval (total) | 420.67 | 2,629.18 | **2,983.63** | **3,828.06** | 609.53 | 4,125.67 |
| — Qdrant full-source scroll | 256.05 | 1,600.34 | **1,813.99** | **2,324.92** | 373.56 | 2,465.88 |
| — BM25 index build (total) | 96.86 | 605.38 | **688.76** | **946.52** | 149.96 | 1,091.66 |
| &nbsp;&nbsp;&nbsp;↳ BM25 tokenization | 87.07 | 544.17 | *617.66* | *849.86* | 138.42 | 992.23 |
| &nbsp;&nbsp;&nbsp;↳ BM25 TF/IDF struct | 9.79 | 61.22 | *65.61* | *98.91* | 11.53 | 127.75 |
| — Qdrant vector search | 65.60 | 410.03 | 458.47 | 673.02 | 81.98 | 838.31 |
| — BM25 query scoring | 1.53 | 9.56 | 8.95 | 17.66 | 1.54 | 26.45 |
| — RRF fusion | 0.007 | 0.05 | 0.05 | 0.06 | 0.01 | 1.01 |
| NLI total | 439.92 | 2,749.48 | 1,250.00 | 11,093.26 | 0.00 | 19,624.29 |

> **Per-repetition thermal variance disclosure:** Mode A `rep1` ran unthrottled (`113.39 s`, scroll p50 `484.2 ms`, BM25 p50 `236.7 ms`, NLI p50 `441.0 ms`), whereas `rep2–rep5` ran under Windows thermal/CPU throttling (`149.00–214.06 s`, scroll p50 `1,769.5–2,019.9 ms`, BM25 p50 `636.7–736.9 ms`). In Mode B, CPU throttling eased (`168.77–232.72 s`). All Milestone 3 comparisons must therefore execute **baseline and candidate back-to-back** in the same thermal window and verify **relative p50 ratios** in addition to absolute ms.

---

## 2. Controlled `httpx.Client` Micro-Probe (`10` Samples per Mode, Warm Ollama)

| Client Strategy | Init p50 (ms) | Total p50 (ms) | Total p95 (ms) | Min (ms) | Max (ms) | Stdev (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Ephemeral `with httpx.Client()` (current production default) | `364.72` | **`2,455.69`** | `2,519.14` | `2,422.14` | `2,521.16` | `36.50` |
| **Persistent `httpx.Client` (reused connection)** | `0.00` | **`30.11`** | **`53.90`** | `26.10` | `69.02` | `12.72` |
| **Measured delta** | **`-364.72 ms`** | **`-2,425.58 ms` (`-98.8%`, `81.6×` faster)** | **`-2,465.24 ms`** | — | — | — |

This single root cause (`OllamaEmbeddingProvider._request_embeddings` creating and discarding a fresh `httpx.Client` on every request when no client is injected) explains **`~2.4 seconds` per claim** on Windows localhost (new `httpx.Client` initialization `~365 ms` plus fresh TCP/IPv6-to-IPv4 localhost connection setup `~2,060 ms`). This reproduces across two independent probe runs (`2,789.03 ms → 41.23 ms`, and `2,455.69 ms → 30.11 ms`).

---

## 3. Legacy Evaluation Harness Diagnostic Overhead (Mode C, Separate 1 Pass, Cached)

| Harness Operation | Sum (s) | Share of Diag | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Preload (`4` doc pools + `4` BM25 indexes) | `10.74` | (one-time) | — | — | — |
| Per-claim diagnostic total (`n = 32`) | `87.10` | 100.0% | 2,721.73 | **1,867.54** | 7,324.45 |
| — Redundant `ret.retrieve(top_k=5)` | `39.44` | **45.29%** | 1,232.65 | **816.37** | 3,327.42 |
| — Redundant `ret.retrieve(top_k=10)` | `40.26` | **46.23%** | 1,258.15 | **871.46** | 3,455.56 |
| — `dense_full` Qdrant search | `7.17` | 8.23% | 224.13 | 144.69 | 585.70 |
| — `bm25_full` scoring (preloaded) | `0.17` | 0.20% | 5.33 | 3.59 | 14.01 |
| — Gold chunk scan | `0.05` | 0.05% | 1.45 | 1.07 | 3.78 |

**91.52%** (`79.71 s / 87.10 s`) of cached per-claim diagnostic overhead comes strictly from calling `ret.retrieve(top_k=5)` and `ret.retrieve(top_k=10)` **after** `pipeline.verify_text()` already retrieved and `dense_full` + `doc_bm25` already ranked the entire pool! (Without embedding caching, the legacy harness also issued **3× extra Ollama HTTP requests per claim**.)

---

## 4. Cold-Start & Memory Observations

- **Cold NLI model load (`DeBERTa FP32`):** `4,215.20 ms` (first warm-up inference: `145.40 ms`).
- **Process RSS:** start `144.44 MiB` → after model load `1,110.84 MiB` → peak `1,258.73 MiB` → end `736.55 MiB`.

---

## 5. Ranked Optimization Recommendations (Input to Milestone 3)

| Rank | Optimization | Measured Target Cost | Expected Retrieval p50 Reduction | Risk | Behavioral Parity |
|---:|---|---|---:|---|---|
| **1** | **Reuse persistent `httpx.Client` inside `OllamaEmbeddingProvider`** (with clean `close()` lifecycle and safe thread/timeout handling) | `2,803.6 ms` (probe: `2,455.7 ms → 30.1 ms`) | **`~55–62%` uncached** (`-2.4 s/claim`) | Low | Exact (identical HTTP payload & float vectors) |
| **2** | **Cache immutable source-scoped `(passage pool, BM25Index)` keyed by source identity + index generation**, invalidated on every source upsert/replace/delete | `907.9 ms` scroll + `375.9 ms` BM25 build (`= 1,283.8 ms`, **`~90%` of BM25 is tokenization**) | **`~28–80%`** (uncached / cached, `-1.3 s/claim`) | Medium (invalidation correctness critical) | Exact (same `RetrievedPassage` objects, same `BM25Index` scores, same ranking order) |
| **3** | **Eliminate redundant `retrieve(top_k=5/10)` in evaluation harness** by reusing `dense_full` + `doc_bm25` ranks to compute RRF diagnostics | `79.71 s` / `87.10 s` (**`91.5%`** of diag overhead) | Harness-only (`-1.7 s/claim` cached, `-9 s/claim` uncached) | Low | Exact |
| **4** | *Do NOT optimize now:* `rrf_ms` (`0.03 ms`), `bm25_score_ms` (`5.13 ms`), `windowing_ms` (`5.03 ms`), `aggregation_ms` (`0.50 ms`), `extraction_ms` (`0.12 ms`) | Combined `< 11 ms` (`< 0.2%` of pipeline) | Negligible | N/A | N/A |
