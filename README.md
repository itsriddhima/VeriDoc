# VeriDoc

**Know what your AI can actually prove.**

VeriDoc independently evaluates factual claims in external AI-generated answers against user-provided source documents (PDFs and public web pages). It is an evidence-grounded verification backend—not a chatbot or document QA assistant.

---

## Core Verification Workflow

1. **Ingest evidence:** Upload PDFs or submit public HTTP(S) URLs. Extracted pages are stored in SQLite and indexed into local Qdrant using Ollama embeddings.
2. **Extract & decompose claims:** Split an AI-generated response into sentence candidates and (where supported) atomic sub-claims.
3. **Retrieve evidence:** Run source-scoped dense retrieval (`top_k=5`) against Qdrant.
4. **Window & filter:** Build `window_2` sentence windows and apply relevance filtering prior to NLI.
5. **Score & reason:** Evaluate kept windows with local CPU NLI (`cross-encoder/nli-MiniLM2-L6-H768`, ONNX) and deterministic single-window arithmetic checks.
6. **Aggregate verdict:** Emit a conservative verdict with window-level provenance.

### Verdict Semantics

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | Decisive entailment evidence supports the claim without unresolved conflict. |
| `CONTRADICTED` | Decisive contradiction evidence or grounded arithmetic refutes the claim. |
| `INSUFFICIENT_EVIDENCE` | Default conservative abstention when evidence is missing, weak, neutral, or conflicting. |

---

## Architecture

```mermaid
flowchart LR
    Client[API Client] -->|PDF / URL| Ingest["Document / Web Ingestion"]
    Ingest --> SQL[(SQLite)]
    Ingest --> Qdrant[(Local Qdrant)]
    Client -->|Response + Source IDs| Verify["POST /api/v1/verify"]
    Verify --> Extract["Claim Extraction & Decomposition"]
    Extract --> Ret["Dense Retrieval (Ollama nomic-embed-text)"]
    Ret --> Win["Windowing + Relevance Filter"]
    Win --> NLI["ONNX NLI (MiniLM)"]
    Win --> Arith["Arithmetic Reasoning"]
    NLI --> Agg["Conflict-Aware Aggregation"]
    Arith --> Agg
    Agg --> Out["Verdict + Evidence Provenance"]
```

---

## Technology Stack

- **Backend API:** Python, FastAPI, Pydantic, SQLAlchemy 2.x, Alembic, SQLite
- **Retrieval & Embeddings:** Local Qdrant, Ollama (`nomic-embed-text`, 768-dim)
- **Verification / NLI:** ONNX Runtime (`cross-encoder/nli-MiniLM2-L6-H768`, CPU float32)
- **PDF & Web Extraction:** `pypdf` (with uncommitted table-extraction work in `pdf_extractor.py`), `WebFetcher`, `HTMLExtractor`
- **Not yet in repository:** Frontend UI, browser extension, automated answer revision, authentication/authorization.

---

## Evaluation Snapshot (Diagnostic 60-Claim Synthetic Benchmark)

On the **60-claim synthetic diagnostic benchmark** (`experimental_m1_6` policy, `cross-encoder/nli-MiniLM2-L6-H768`):

| Run | Accuracy | Macro-F1 | `CONTRADICTED` P | False `SUPPORTED` | False `CONTRADICTED` | Irrelevant Kept | Compound Split |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`b8d1847`) | 46.7% (`28/60`) | 44.6% | 63.6% | 0.0% (`0/39`) | 10.3% (`4/39`) | 32.6% (`30/92`) | 16.7% (`1/6`) |
| `VD-F001` (`dc5c181`) | 48.3% (`29/60`) | 46.5% | 66.7% | 0.0% (`0/39`) | 10.3% (`4/39`) | 32.6% (`30/92`) | 16.7% (`1/6`) |
| `VD-F002` (`6b5d790`) | 48.3% (`29/60`) | 47.0% | **80.0%** | 0.0% (`0/39`) | **5.1% (`2/39`)** | **7.7% (`4/52`)** | 16.7% (`1/6`) |
| `VD-F003` (`a756697`) | 48.3% (`29/60`) | 47.0% | **80.0%** | 0.0% (`0/39`) | **5.1% (`2/39`)** | 10.3% (`6/58`) | 16.7% (`1/6`) |
| **`VD-F005` (`bd584d6`)** | **48.3% (`29/60`)** | **47.0%** | **80.0%** | **0.0% (`0/39`)** | **5.1% (`2/39`)** | 15.4% (`10/65`) | **66.7% (`4/6`)** |

### V1 Improvements Summary

| Component | Original issue | V1 correction | Evidence of improvement |
|---|---|---|---|
| Arithmetic reasoning | Same-window `1.18 < 1.04` overridden by `E=0.956` | Same-window contradiction precedence (`dc5c181`) | `SB-C4` fixed; `0` regressions |
| Evidence relevance | Entity=2.0 + 50% cliff admitted unrelated windows; permissive focusing | Smooth IDF weighting + strict-subset focusing (`6b5d790`) | False contradictions **-50%** (`4 → 2`); irrelevant windows **-86.7%** (`30 → 4`) |
| Retrieval | Dense-only `top_k=5` missed 4 target chunks | Hybrid BM25 + Dense RRF (`a756697`) | Chunk `R@5` **`78.1% → 87.5%`**, `MRR` **`0.683 → 0.748`** (`+0.15 ms` BM25) |
| Contradiction reasoning | 4 false contradictions (2 relevance, 2 NLI) | 2 fixed via relevance (`6b5d790`); 2 NLI errors remain | `CONTRADICTED` precision **`63.6% → 80.0%`** |
| Compound claims | Unresolved `they`/`their`/`its` blocked splitting | Conservative antecedent resolution (`bd584d6`) | Decomposition **`16.7% → 66.7%`** (`4×` gain) |

> **Important distinction:** End-to-end diagnostic accuracy (`48.3%`) is **not** production performance and is distinct from isolated model-level NLI accuracy. Full backend suite: **`662 passed, 8 skipped, 0 failed`**.

---

## Important Limitations

- **NLI capability:** Small cross-encoder (`MiniLM2-L6-H768`) is the largest failure bucket (`13/32` baseline failures).
- **Relevance gating & tables:** `39/51` expected pages survived gating; `30/92` kept windows were irrelevant; numerical/table accuracy is `1/6` (`16.7%`).
- **Retrieval:** Dense-only `top_k=5` missed 4 target chunks where BM25 ranked #1–#3.
- **Compound claims:** Deterministic decomposition succeeded on `1/6` (`16.7%`) compound benchmark claims.
- **Security / ops:** No auth, authorization, OCR for scanned PDFs, or multi-tenant isolation.

---

## Engineering Transparency

VeriDoc maintains an evidence-based engineering record directly in this repository:

- [Architecture Overview](docs/architecture/ARCHITECTURE.md) & [ADRs (`ADR-001`–`ADR-007`)](docs/architecture/README.md#architecture-decision-records)
- [Failure Registry (`FAILURE_ANALYSIS.md`)](docs/engineering/FAILURE_ANALYSIS.md)
- [Known Limitations (`KNOWN_LIMITATIONS.md`)](docs/engineering/KNOWN_LIMITATIONS.md)
- [Engineering Log (`ENGINEERING_LOG.md`)](docs/engineering/ENGINEERING_LOG.md) *(prior Dec 5–13 history: [docs/engineering-log.md](docs/engineering-log.md))*
- [Evaluation Methodology (`EVALUATION_METHODOLOGY.md`)](docs/evaluation/EVALUATION_METHODOLOGY.md)
- [Baseline Report (`BASELINE_REPORT.md`)](docs/evaluation/BASELINE_REPORT.md)
- [Regression History (`REGRESSION_HISTORY.md`)](docs/evaluation/REGRESSION_HISTORY.md)
- [Benchmark Results Index (`BENCHMARK_RESULTS.md`)](docs/evaluation/BENCHMARK_RESULTS.md)

---

## Setup & Tests

```powershell
# Run backend tests using the dedicated virtual environment
backend\.venv\Scripts\python.exe -m pytest backend\tests -q

# Run targeted verification pipeline & arithmetic precedence tests
backend\.venv\Scripts\python.exe -m pytest backend\tests\test_arithmetic_precedence.py backend\tests\test_verification_pipeline.py -q
```

### Key API Endpoints

- `GET /health`
- `POST /api/v1/documents`, `GET /api/v1/documents/{document_id}`, `DELETE /api/v1/documents/{document_id}`, `POST /api/v1/documents/{document_id}/retrieve`
- `POST /api/v1/claims/extract`
- `POST /api/v1/verify`
- `/api/v1/web-sources`

---

## Contributing

1. Verify claims against actual code, diffs, tests, and benchmark JSON outputs.
2. Register meaningful failures in [FAILURE_ANALYSIS.md](docs/engineering/FAILURE_ANALYSIS.md) instead of hiding them.
3. Record material design choices as a new sequential `ADR-NNN` under `docs/architecture/decisions/`.
4. Never commit private PDFs, `.env` files, secrets, model weights, SQLite databases, or Qdrant runtime data.
