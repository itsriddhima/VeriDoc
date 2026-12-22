# VeriDoc implementation status

**Audited:** 13 December 2026  
**Repository:** working tree at audit time; not all changes are committed.

This status distinguishes code existence from passing tests and from the
locked product target. Status terms are defined in the
[documentation index](README.md#status-vocabulary).

## Current implementation

| Feature | Implementation status | Validation status and evidence |
|---|---|---|
| FastAPI app, health route, dependency injection, and SQLite configuration | Implemented | Tested: relevant tests passed in the full suite. [main.py](../../backend/app/main.py), [database.py](../../backend/app/core/database.py), [test_database.py](../../backend/tests/test_database.py), [test_app_lifespan.py](../../backend/tests/test_app_lifespan.py) |
| PDF upload, pypdf page extraction, local UUID file storage, SQL page persistence, Qdrant indexing | Implemented | Tested: relevant tests passed in the full suite. [documents.py](../../backend/app/api/routes/documents.py), [document_service.py](../../backend/app/services/document_service.py), [pdf_extractor.py](../../backend/app/services/pdf_extractor.py), [test_document_lifecycle.py](../../backend/tests/test_document_lifecycle.py), [test_m1_persistence_and_lifecycle.py](../../backend/tests/test_m1_persistence_and_lifecycle.py) |
| PDF retrieval scoped to a document, including page and score metadata | Implemented | Tested: retrieval/API tests passed in the full suite. [evidence_retrieval.py](../../backend/app/services/evidence_retrieval.py), [vector_store.py](../../backend/app/services/vector_store.py), [test_documents.py](../../backend/tests/test_documents.py), [test_vector_store.py](../../backend/tests/test_vector_store.py) |
| Web URL fetching, readable HTML extraction, persistence, scoped retrieval, and retryable deletion | Implemented | Tested: relevant tests passed in the full suite. [web_fetcher.py](../../backend/app/services/web_fetcher.py), [web_source_service.py](../../backend/app/services/web_source_service.py), [test_web_fetcher.py](../../backend/tests/test_web_fetcher.py), [test_web_source_service.py](../../backend/tests/test_web_source_service.py) |
| SQLAlchemy models, constraints, source association, and Alembic revisions | Implemented | Tested: model and migration tests passed in the full suite. [models](../../backend/app/models/), [alembic/](../../alembic/), [test_models.py](../../backend/tests/test_models.py), [test_m1_web_models_and_migrations.py](../../backend/tests/test_m1_web_models_and_migrations.py) |
| Claim candidate extraction, limited deterministic decomposition, and persistence | Partially implemented | Tested: claim API/decomposition tests passed. [claims.py](../../backend/app/api/routes/claims.py), [claim_extraction.py](../../backend/app/services/claim_extraction.py), [claim_decomposer.py](../../backend/app/services/claim_decomposer.py), [claim_persistence.py](../../backend/app/services/claim_persistence.py), [test_claims.py](../../backend/tests/test_claims.py), [test_claim_decomposer.py](../../backend/tests/test_claim_decomposer.py). Candidates are not confirmed factual claims; decomposition handles only narrow comma-plus-“and” patterns. |
| NLI verification and claim verdict policy | Planned | Not tested as a production feature: no verifier, entailment integration, calibration, or verdict service found. |
| Generation-provider adapter and automated answer revision | Planned | Not tested as a production feature: no production provider client or revision orchestration found. |
| Re-verification, persisted verification report, UI, Chrome extension | Planned | Not tested: no end-to-end run/report API, frontend, or extension source tree found. |
| OCR for scanned PDFs | Planned | Not tested: local Tesseract is a stated preference, but no executable integration or OCR code was found. |
| Authentication, authorization, and user/tenant data isolation | Proposed | Not implemented or tested: no auth dependency or ownership model was found; required access-control behavior has not been decided. Source-ID filters are not access control. |
| Labelled NLI quality comparison | Blocked | Not run: no suitable labelled claim/evidence dataset was supplied. |
| Live generation-provider evaluation | Blocked | Skipped: provider credentials were absent; current availability and free-tier access remain unknown. |

The claim extraction endpoint currently creates a persisted `ExtractionRun`
and its claim rows. It does not create `RunDocument` source associations or
trigger evidence retrieval. The web-source API handles one submitted URL as
one logical source/current page; crawling is not implemented.

## Benchmark status

The isolated pipeline is described in the [benchmark README](../../benchmarks/README.md). The pinned
MiniLM and DeBERTa candidates completed CPU smoke and performance runs; these
runs do not establish model quality. The report records 20 single-pair timing
repeats and process RSS. No labelled dataset was supplied, so accuracy,
macro-F1, and per-class precision/recall are pending. Groq
`openai/gpt-oss-120b` and Gemini `gemini-4-hydrogen` provider tests were skipped
for missing credentials; current provider availability and free-tier access
were not verified. Generated result files are local and git-ignored; regenerate
them with the benchmark entry point when needed.

ADR-006 remains **Proposed**. No model has been selected.

## Latest test result

The complete backend suite was run from `backend/` on 13 December 2026 with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Result: **293 passed, 0 failed, 1 warning, in 64.09 seconds**. The warning is
Starlette's deprecation notice about using `httpx` with `TestClient`. This is a
point-in-time result; rerun the suite after subsequent changes.

## Worktree caveat

At audit time the worktree already contained uncommitted changes in document
and claim APIs/tests and an untracked `claim_persistence.py`, alongside the
untracked benchmark tooling. The claim-persistence status above describes the
code present in that worktree, not a claim that it has been merged or released.
