# VeriDoc Architecture

**Status date:** 2026-12-27  
**Base commit:** `b8d18475539deaa3773f36be373e62492baaa887` (tag: `baseline-b8d1847`, branch: `main`)  
**Scope:** Current implemented backend pipeline vs. planned product capabilities. For the earlier 13 December 2026 pre-pipeline snapshot, see [system-architecture.md](system-architecture.md).

---

## 1. Product Boundary

VeriDoc independently evaluates factual claims from external AI-generated answers against user-provided source documents (PDFs and public web pages). It is **not** a conversational chatbot, RAG answer generator, or general QA assistant.

The implemented system covers backend ingestion, persistence, retrieval, evidence windowing, relevance filtering, local NLI inference, deterministic arithmetic checking, and conservative verdict aggregation. Automated answer revision, frontend UI, browser extension, authentication, and multi-tenant isolation are **not** implemented.

---

## 2. Implemented Pipeline Architecture

```mermaid
flowchart LR
    Client[API Client] -->|PDF / URL| Ingest[Ingestion API]
    Client -->|Response Text + Source IDs| VerifyAPI["POST /api/v1/verify"]

    subgraph Ingestion
        Ingest --> DocSvc[DocumentService]
        Ingest --> WebSvc[WebSourceService]
        DocSvc --> PDF[pdf_extractor.py]
        WebSvc --> WebFetch[web_fetcher.py + html_extractor.py]
        DocSvc --> SQL[(SQLite / SQLAlchemy)]
        WebSvc --> SQL
        DocSvc --> Retrieval[EvidenceRetrievalService]
        WebSvc --> Retrieval
        Retrieval --> Chunker[text_chunker.py]
        Retrieval --> Ollama["Ollama (nomic-embed-text)"]
        Retrieval --> Qdrant[(Local Qdrant)]
    end

    subgraph Verification["VerificationPipelineService"]
        VerifyAPI --> Extract[claim_extraction.py]
        Extract --> Decomp[claim_decomposer.py]
        Decomp --> Retrieve[Dense Qdrant Retrieval top_k=5]
        Retrieve --> Window["evidence_windowing.py (window_2)"]
        Window --> Relevance[claim_relevance.py]
        Relevance --> NLI["nli_provider.py (ONNX MiniLM)"]
        NLI --> Agg[verdict_aggregation.py]
        Relevance --> Arith[claim_reasoning.py]
        Arith --> Merge["_combine_with_arithmetic()"]
        Agg --> Merge
    end

    Merge --> Report[Atomic & Claim Verdicts]
```

> **Note:** `backend/app/services/bm25.py` exists in the working tree as an untracked experimental module and is **not** wired into `VerificationPipelineService`. `backend/app/services/pdf_extractor.py` also contains uncommitted table-extraction changes that have not yet been used to re-index the historical Qdrant collection.

---

## 3. Core Verification Stages

| Stage | Module | Current Behavior | Known Status / Caveats |
|---|---|---|---|
| 1. PDF / Web ingestion | [pdf_extractor.py](../../backend/app/services/pdf_extractor.py), [web_fetcher.py](../../backend/app/services/web_fetcher.py) | Extracts page-aware PDF text or public HTTP(S) HTML; persists to SQLite and indexes chunks into Qdrant. | Historical Qdrant index used flattened `pypdf` tables (`VD-F002`/extraction); OCR not implemented. |
| 2. Claim extraction & decomposition | [claim_extraction.py](../../backend/app/services/claim_extraction.py), [claim_decomposer.py](../../backend/app/services/claim_decomposer.py) | Deterministic sentence splitting and narrow comma-plus-"and" decomposition. | Fails on complex/multi-clause compounds (`VD-F005`); `decomposition_limitation` forces conservative abstention. |
| 3. Evidence retrieval | [evidence_retrieval.py](../../backend/app/services/evidence_retrieval.py), [vector_store.py](../../backend/app/services/vector_store.py) | Dense-only cosine retrieval using Ollama `nomic-embed-text` (768-dim) and Qdrant (`top_k=5`, `chunk_size=800`, `chunk_overlap=120`). | Misses exact lexical/numeric chunks on 4 benchmark claims where BM25 ranks #1–#3 (`VD-F003`). |
| 4. Evidence windowing | [evidence_windowing.py](../../backend/app/services/evidence_windowing.py) | Builds overlapping `window_2` sentence windows from retrieved passages. | Can separate qualifying context sentences from target numeric/action sentences. |
| 5. Relevance filtering | [claim_relevance.py](../../backend/app/services/claim_relevance.py) | Filters candidate windows by term coverage and entity weighting before NLI. | Rejects 12/51 expected pages (notably multi-row tables) while letting 30/92 irrelevant windows reach NLI (`VD-F002`). |
| 6. NLI inference | [nli_provider.py](../../backend/app/services/nli_provider.py) | Local CPU ONNX inference using `cross-encoder/nli-MiniLM2-L6-H768` (rev `b95119ce...`). | Largest remaining failure bucket (13/32 baseline failures) on paraphrases, exceptions, and numeric bounds. |
| 7. Deterministic arithmetic reasoning | [claim_reasoning.py](../../backend/app/services/claim_reasoning.py) | Evaluates explicit numeric comparison expressions grounded in a single evidence window. | Does not yet handle general percentage/ratio or multi-row table aggregations. |
| 8. Verdict aggregation & precedence | [verdict_aggregation.py](../../backend/app/services/verdict_aggregation.py), [verification_pipeline.py](../../backend/app/services/verification_pipeline.py) | Conflict-aware aggregation under `experimental_m1_6` thresholds, merged with arithmetic findings via `_combine_with_arithmetic`. | Same-window arithmetic contradiction precedence implemented in working tree ([ADR-007](decisions/ADR-007-arithmetic-precedence.md), `VD-F001`). |

---

## 4. API Surface

Mounted routes in [main.py](../../backend/app/main.py):

- `GET /health`
- `POST /api/v1/documents`, `GET /api/v1/documents/{document_id}`, `DELETE /api/v1/documents/{document_id}`, `POST /api/v1/documents/{document_id}/retrieve`
- `POST /api/v1/claims/extract`
- `POST /api/v1/verify`
- `/api/v1/web-sources` (ingest, list, get, re-ingest, retrieve, delete)

No authentication, rate limiting, or user/tenant authorization layer exists. UUID source filters isolate queries by source ID only; they are **not** access control.

---

## 5. Related Documentation

- [Architecture index & ADR list](README.md)
- [ADR-007: Same-Window Deterministic Arithmetic Precedence](decisions/ADR-007-arithmetic-precedence.md)
- [Failure Registry](../engineering/FAILURE_ANALYSIS.md)
- [Known Limitations](../engineering/KNOWN_LIMITATIONS.md)
- [Evaluation Methodology](../evaluation/EVALUATION_METHODOLOGY.md)
- [Regression History](../evaluation/REGRESSION_HISTORY.md)
