# VeriDoc

**Evidence-grounded verification for AI-generated answers.**

> **Project status:** Active development  
> **Evaluation status:** Synthetic experiments only. No real-world or production-performance claims are made.

VeriDoc independently evaluates factual claims in external AI-generated answers against user-provided source documents (PDFs and public web pages). It is an evidence-grounded verification backend—not a chatbot or document QA assistant.

## Table of Contents

- [Why VeriDoc](#why-veridoc)
- [Core Verification Workflow](#core-verification-workflow)
- [Architecture](#architecture)
- [Verdict Semantics](#verdict-semantics)
- [Technology Stack](#technology-stack)
- [Evaluation Snapshot](#evaluation-snapshot)
- [Engineering Transparency & Research Artifacts](#engineering-transparency--research-artifacts)
- [Local Setup & Tests](#local-setup--tests)
- [Key API Endpoints](#key-api-endpoints)
- [Engineering Principles](#engineering-principles)
- [Current Limitations](#current-limitations)
- [Roadmap](#roadmap)
- [Research Foundations](#research-foundations)
- [Contributing](#contributing)
- [License](#license)

---

## Why VeriDoc

AI-generated responses can contain unsupported statements, incorrect details, or claims that conflict with supplied source material. Semantic similarity alone cannot establish whether a source actually supports a claim.

VeriDoc combines:
- Evidence retrieval (source-scoped)
- Natural Language Inference (NLI)
- Deterministic checks for selected numerical, negation, and arithmetic cases

The goal is to connect each verdict to inspectable, page- and window-level source provenance while defaulting to conservative abstention when evidence is missing or conflicting.

---

## Core Verification Workflow

1. **Ingest evidence:** Upload PDFs or submit public HTTP(S) URLs. Extracted pages are stored in SQLite and indexed into local Qdrant using Ollama embeddings.
2. **Extract & decompose claims:** Split an AI-generated response into sentence candidates and (where supported) atomic sub-claims.
3. **Retrieve evidence:** Run source-scoped hybrid BM25 + dense RRF retrieval (`top_k=5`) against Qdrant.
4. **Window & filter:** Build `window_2` sentence windows and apply IDF-weighted relevance filtering and strict-subset focusing prior to NLI.
5. **Score & reason:** Evaluate kept windows with local CPU NLI (`cross-encoder/nli-MiniLM2-L6-H768`, ONNX) and deterministic single-window arithmetic checks.
6. **Aggregate verdict:** Emit a conservative, conflict-aware verdict with window-level provenance.

---

## Architecture

```mermaid
flowchart LR
    Client[API Client] -->|PDF / URL| Ingest["Document / Web Ingestion"]
    Ingest --> SQL[(SQLite)]
    Ingest --> Qdrant[(Local Qdrant)]
    Client -->|Response + Source IDs| Verify["POST /api/v1/verify"]
    Verify --> Extract["Claim Extraction & Decomposition"]
    Extract --> Ret["Hybrid Retrieval (BM25 + Dense RRF)"]
    Ret --> Win["Windowing + IDF Relevance Filter"]
    Win --> NLI["ONNX NLI (MiniLM)"]
    Win --> Arith["Arithmetic Reasoning"]
    NLI --> Agg["Conflict-Aware Aggregation"]
    Arith --> Agg
    Agg --> Out["Verdict + Evidence Provenance"]
```

---

## Verdict Semantics

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | Decisive entailment evidence supports the claim without unresolved conflict. |
| `CONTRADICTED` | Decisive contradiction evidence or grounded arithmetic refutes the claim. |
| `INSUFFICIENT_EVIDENCE` | Default conservative abstention when evidence is missing, weak, neutral, or conflicting. |

**Interpretation Rules**
- Verdicts describe consistency with the **selected documents**, not universal factual truth.
- `INSUFFICIENT_EVIDENCE` does **not** mean that a claim is false.
- Missing evidence must not be presented as proof of falsity.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend API | Python 3.11, FastAPI, Pydantic |
| Persistence & migrations | SQLite, SQLAlchemy 2.x, Alembic |
| Retrieval & embeddings | Local Qdrant, Ollama (`nomic-embed-text`, 768-dim), BM25 + RRF |
| Verification / NLI | ONNX Runtime (`cross-encoder/nli-MiniLM2-L6-H768`, CPU float32) |
| PDF & web extraction | `PyMuPDF` (page-aware text extraction, repeated header/footer filtering, basic heading detection, and table extraction into `ExtractedTable` records with page number, column headers, rows, optional title/unit hint, bounding box, and header-bound `to_structured_lines()` output), `pypdf` (PDF header/encryption validation and plain-text fallback on PyMuPDF failure), `WebFetcher`, `HTMLExtractor` |

*Not yet in repository:* Frontend UI, browser extension, automated answer revision, authentication/authorization, OCR for scanned PDFs.

---

## Evaluation Snapshot

> **Scope note:** All figures below come from **synthetic experiments** and are **not** real-world or production-performance claims. End-to-end diagnostic accuracy is distinct from isolated model-level NLI accuracy.

### End-to-End Diagnostic Benchmark (`N = 60` Synthetic Claims, `experimental_m1_6` Policy)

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

### Controlled NLI Experiment 01 (Frozen Evidence, `N = 60`)

Comparing `cross-encoder/nli-MiniLM2-L6-H768` vs. `Xenova/DeBERTa-v3-base-mnli-fever-anli` (FP32 ONNX) on the exact frozen `vdf005` evidence windows (`65` claim-evidence pairs):
- **Accuracy:** `48.3%` (`29/60`) → **`63.3%` (`38/60`)** (`+15.0 pp`, `0` regressions)
- **Macro-F1:** `47.0%` → **`61.7%`** (`+14.7 pp`)
- **FSR / FCR:** `0.0%` / `5.1%` → **`0.0%` / `5.1%`**
- See [EXP01_NLI_COMPARISON.md](EXP01_NLI_COMPARISON.md) for full metrics, runtime/RSS profile, and blockers prior to production integration.

---

## Engineering Transparency & Research Artifacts

### Benchmark Audit & Experiment 01
- [Benchmark Audit (`BENCHMARK_AUDIT.md`)](BENCHMARK_AUDIT.md)
- [Failure Matrix (`FAILURE_MATRIX.csv`)](FAILURE_MATRIX.csv) & [Claim-Level Analysis (`CLAIM_LEVEL_ANALYSIS.csv`)](CLAIM_LEVEL_ANALYSIS.csv)
- [Experiment 01: MiniLM vs. DeBERTa FP32 (`EXP01_NLI_COMPARISON.md`)](EXP01_NLI_COMPARISON.md)
- [Experiment Roadmap (`EXPERIMENT_ROADMAP.md`)](EXPERIMENT_ROADMAP.md)
- [Real-World Evaluation Plan (`REAL_WORLD_EVALUATION_PLAN.md`)](REAL_WORLD_EVALUATION_PLAN.md)

### Architecture, Engineering & Evaluation Docs
- [Architecture Overview](docs/architecture/ARCHITECTURE.md) & [ADRs (`ADR-001`–`ADR-007`)](docs/architecture/README.md#architecture-decision-records)
- [Failure Registry (`FAILURE_ANALYSIS.md`)](docs/engineering/FAILURE_ANALYSIS.md)
- [Known Limitations (`KNOWN_LIMITATIONS.md`)](docs/engineering/KNOWN_LIMITATIONS.md)
- [Engineering Log (`ENGINEERING_LOG.md`)](docs/engineering/ENGINEERING_LOG.md) *(prior Dec 5–13 history: [docs/engineering-log.md](docs/engineering-log.md))*
- [Evaluation Methodology (`EVALUATION_METHODOLOGY.md`)](docs/evaluation/EVALUATION_METHODOLOGY.md)
- [Baseline Report (`BASELINE_REPORT.md`)](docs/evaluation/BASELINE_REPORT.md)
- [Regression History (`REGRESSION_HISTORY.md`)](docs/evaluation/REGRESSION_HISTORY.md)
- [Benchmark Results Index (`BENCHMARK_RESULTS.md`)](docs/evaluation/BENCHMARK_RESULTS.md)

---

## Local Setup & Tests

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.11 | Backend runtime |
| [Ollama](https://ollama.com/) | Local embedding-model runtime (`ollama pull nomic-embed-text`) |
| [Qdrant](https://qdrant.tech/) | Vector storage and retrieval |

### Running Tests

```powershell
# Run backend tests using the dedicated virtual environment
backend\.venv\Scripts\python.exe -m pytest backend\tests -q

# Run targeted verification pipeline & arithmetic precedence tests
backend\.venv\Scripts\python.exe -m pytest backend\tests\test_arithmetic_precedence.py backend\tests\test_verification_pipeline.py -q
```

FastAPI interactive documentation is typically available at `http://localhost:8000/docs` when the backend is running.

---

## Key API Endpoints

- `GET /health`
- `POST /api/v1/documents`, `GET /api/v1/documents/{document_id}`, `DELETE /api/v1/documents/{document_id}`, `POST /api/v1/documents/{document_id}/retrieve`
- `POST /api/v1/claims/extract`
- `POST /api/v1/verify`
- `/api/v1/web-sources`

Consult the running OpenAPI schema for request/response models, validation rules, and error details.

---

## Engineering Principles

| Principle | Engineering Requirement |
|---|---|
| Independent verification | Keep verification separate from the system that generated the answer. |
| Evidence before verdicts | Assess claims against retrieved source passages, not similarity scores alone. |
| Conservative decisions | Abstain when evidence does not justify a stronger verdict. |
| Traceability | Preserve the relationship between claims, evidence, and source documents. |
| Isolation | Scope retrieval to the documents selected for verification. |
| Testable components | Keep extraction, retrieval, inference, and verdict logic separable. |

---

## Current Limitations

- **NLI capability:** Small cross-encoder (`MiniLM2-L6-H768`) is the primary failure bucket (`17/31` errors in `vdf005` as earliest failure stage).
- **Table extraction & numerical reasoning:** In the pre-PyMuPDF synthetic baseline (`vdf005`), flattened tables lost column-header binding and multi-row claims failed single-row relevance gating (`1/6` table/numeric accuracy, including an accidental pass on `KR-N2` via `1.0 > 642.0`). Structure-aware PyMuPDF extraction is now committed in `backend/app/services/pdf_extractor.py`, though end-to-end benchmark re-evaluation and multi-row/complex table handling remain open.
- **Context binding:** Evidence chunks omit document-level entity/subject headers (leaving `VM-S1..S5` neutral on both MiniLM and DeBERTa).
- **Evaluation generalization:** Current benchmark is small (`N = 60`) and synthetic; real-world PDF evaluation is planned in [REAL_WORLD_EVALUATION_PLAN.md](REAL_WORLD_EVALUATION_PLAN.md).
- **Security / ops:** No authentication, authorization, OCR for scanned PDFs, or multi-tenant isolation.

---

## Roadmap

- [ ] Evaluate DeBERTa-v3-base FP32 end-to-end (with `tokenizer_config.json` resolved) on an independent real-world PDF dev split.
- [ ] Evaluate the committed PyMuPDF table extraction + column/row binding end-to-end on real-world PDFs and improve multi-row relevance gating.
- [ ] Fix strict arithmetic operand binding (`KR-N2`) and numeric-bound checks.
- [ ] Test document-level entity/subject header injection and adjacent-sentence windowing.
- [ ] Expand evaluation with larger, independently annotated real-world PDF datasets.
- [ ] Build a browser-based verification interface and explore browser-extension integration.

---

## Research Foundations

| Paper / Resource | Relevance |
|---|---|
| [FEVER: a Large-scale Dataset for Fact Extraction and VERification](https://aclanthology.org/N18-1074/) | Fact verification dataset and task formulation. |
| [Evidence Retrieval is Almost All You Need for Fact Verification](https://aclanthology.org/2024.findings-acl.551/) | Evidence retrieval for fact verification. |
| [From Relevance to Utility: Evidence Retrieval with Feedback for Fact Verification](https://aclanthology.org/2023.findings-emnlp.422/) | Evidence utility and retrieval feedback. |
| [Evidence Retrieval for Fact Verification using Multi-stage Reranking](https://aclanthology.org/2024.findings-emnlp.428/) | Multi-stage evidence reranking. |
| [RAGTruth](https://aclanthology.org/2024.acl-long.585/) | Hallucination evaluation in retrieval-augmented generation. |
| [ARES](https://arxiv.org/abs/2311.09476) | Automated evaluation of retrieval-augmented generation. |
| [RAGChecker](https://arxiv.org/abs/2408.08067) | Fine-grained diagnostics for RAG systems. |

*These references provide research context; their methods should not be assumed to be implemented in VeriDoc unless reflected in the codebase.*

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution licensing terms and repository conventions.

1. Verify claims against actual code, diffs, tests, and benchmark JSON outputs.
2. Register meaningful failures in [FAILURE_ANALYSIS.md](docs/engineering/FAILURE_ANALYSIS.md) instead of hiding them.
3. Record material design choices as a new sequential `ADR-NNN` under `docs/architecture/decisions/`.
4. For substantial changes, open an issue describing the problem and proposed approach before submitting a PR.
5. Never commit private PDFs, `.env` files, secrets, model weights, SQLite databases, or Qdrant runtime data.

---

## License

First-party VeriDoc source code is licensed under the **GNU Affero General Public License v3.0 only** (`AGPL-3.0-only`). See [LICENSE](LICENSE) for the full license text.

- **Third-party components:** External libraries, models, datasets, and user-uploaded documents remain under their own respective licenses—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **PyMuPDF:** Used under the **GNU AGPLv3** option of its dual license (no Artifex commercial license is used).
- **Dependency policy:** See [docs/licensing/DEPENDENCY_POLICY.md](docs/licensing/DEPENDENCY_POLICY.md).
- **Commercial hosting & network use (AGPL Section 13):** Commercial hosting, deployment, customization, and enterprise services are permitted provided you comply with `AGPL-3.0-only`. Operators running a network-accessible deployment (especially modified versions) must prominently offer users access to the exact Corresponding Source for the deployed version **at no charge**.
  - **Local development defaults:** Without configuration, `VERIDOC_SOURCE_CODE_URL` defaults to the repository URL and `VERIDOC_DEPLOYED_REVISION` is unset (`null`). Local startup continues to work normally, and OpenAPI marks the URL as a development default.
  - **Production requirements:** Before exposing a hosted deployment, set `VERIDOC_DEPLOYED_REVISION` to the exact full 40-character Git commit SHA of the running build and `VERIDOC_SOURCE_CODE_URL` to an immutable permalink containing that exact SHA as a URL path segment (e.g., `https://github.com/itsriddhima/VeriDoc/tree/<FULL_COMMIT_SHA>`). Moving branch URLs such as `/tree/main` and mismatched or malformed values are rejected at settings validation time. Never include credentials, tokens, or local paths in the URL.
  - **What is excluded:** Customer data, uploaded PDFs, SQLite databases, Qdrant indexes, `.env` files, API credentials, and secrets are **not** part of the Corresponding Source.
  - Exposing `/legal` and OpenAPI links supports discoverability, but does **not** by itself guarantee AGPL compliance.
