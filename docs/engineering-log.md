# VeriDoc Engineering Log

## Project Goal
Build an independent verification system that checks factual claims in external AI-generated responses against user-provided source documents.

## Current MVP Sprint
Four-day MVP implementation sprint focused on delivering a working end-to-end demonstration.

---

## 5 December 2026

### PDF Ingestion and Storage
**Status:** Implemented and tested
**Commit:** `7684ed0`

- FastAPI backend foundation.
- PDF upload and validation.
- Page-aware PDF text extraction.
- UUID-based file storage, retrieval, and deletion.
- Atomic file replacement and failure handling.
- 23 tests passed in the last confirmed full-suite run.
- Real PDF upload manually verified; stored file SHA-256 matched the original.

**Known limitations:**
- No database persistence for document metadata.
- No authentication or authorization.
- No OCR for scanned PDFs.
- No document listing endpoint.

### Text Preprocessing
**Status:** Implemented and tested

**Files:**
- `backend/app/services/text_preprocessor.py`
- `backend/tests/test_text_preprocessor.py`

**Implemented:**
- Sentence segmentation.
- Original text preservation.
- Zero-based sentence indexing.
- Original character offsets.
- Compound sentence preservation.
- Empty input and basic decimal handling.

**Design decisions:**
- One factual source sentence remains one extracted claim.
- Preserve original wording and character positions.
- Do not split compound sentences during extraction.

**Tests:** 6 passed, 0 failed, 0.08 seconds.

**Known limitations:**
- Abbreviation-aware segmentation not implemented.
- Factual claim identification not implemented.
- Claim extraction API not implemented.

---

## Environment Notes

Latest text preprocessing test run:
- Python: 3.13.17
- Pytest: 9.2.0
- Interpreter: `AI-Engineering/EvidenceGuard/.venv`

Verify the intended VeriDoc environment before installing dependencies.

---

## Current State (13 December 2026)

The earlier status table was a December 2026 implementation checkpoint and is
superseded by this current snapshot and the detailed
[implementation status](architecture/implementation-status.md).

| Component | Current status |
|---|---|
| FastAPI API and service foundation | Tested |
| PDF ingestion, local file storage, SQL persistence, and Qdrant indexing | Tested |
| PDF-scoped evidence retrieval and document lifecycle | Tested |
| Web-source fetching, extraction, persistence, retrieval, and deletion | Tested |
| Claim-candidate extraction and persistence | Partially implemented; tests pass |
| Alembic migrations and SQLAlchemy models | Tested |
| NLI claim verification and verdict generation | Planned; not implemented |
| Generation-provider integration and answer revision | Planned; not implemented |
| Full verification workflow and report delivery | Planned; not implemented |
| Frontend and Chrome extension | Planned; not implemented |
| Authentication, authorization, and user-level data isolation | Proposed; no controls implemented |

The complete backend suite was run on 13 December 2026: 293 passed, with one
Starlette/httpx deprecation warning. Claim-extraction and document-retrieval
work visible in the current worktree includes uncommitted changes.

---

## Next Tasks

1. Configure Alembic and create the initial database migration.
2. Implement document persistence services.
3. Integrate document ingestion with database persistence.
4. Implement extraction run and claim persistence.
5. Add persistence and lifecycle integration tests.
6. Implement evidence retrieval and verification.
7. Build the end-to-end verification workflow.

---

## Engineering Entry Template

### Feature:
**Status:** Planned / Implemented / Tested / Completed

### Files changed:
-

### Implementation:
-

### Design decisions:
-

### Tests:
-

### Results:
-

### Known limitations:
-

### Next action:
-

### Commit:
- Record only after a commit is actually created.

---

## 5 December 2026: Environment Isolation and Regression Testing

### Feature: Dedicated VeriDoc Python Environment

**Status:** Completed and verified

**Environment:**
- Python: 3.13.17
- Virtual environment: `backend/.venv`
- Interpreter: `backend/.venv/Scripts/python.exe`

**Issue encountered:**
- Pydantic could not import `ArgsKwargs` from `pydantic_core`.
- Root cause: inconsistent compiled package installation.

**Resolution:**
- Force-reinstalled `pydantic==2.14.4`.
- Force-reinstalled `pydantic-core==2.50.5`.
- Verified successful imports and matching versions.

### Regression Test Results

**Status:** Passed

- Total tests: 29
- Passed: 29
- Failed: 0
- Collection errors: 0
- Execution time: 1.13 seconds

**Remaining warning:**
- Starlette reports an httpx deprecation warning involving TestClient.
- No test failures currently result from this warning.
- Dependency compatibility review remains pending.

**Next action:**
- Begin claim extraction implementation.

---

## 5 December 2026: Claim Extraction Foundation

**Status:** Implemented; targeted tests passed.

### Files added
- `backend/app/schemas/claim.py`
- `backend/app/services/claim_extraction.py`
- `backend/tests/test_claim_schema.py`
- `backend/tests/test_claim_extraction.py`

### Functionality
- Defined request and response schemas.
- Added a 100,000-character input limit.
- Extracts sentence candidates from AI-generated responses.
- Preserves original sentence text and character offsets.
- Assigns sequential claim indexes.
- Preserves compound sentences as single candidates.

### Tests
- Claim schema: 6 passed.
- Claim extraction: 5 passed.
- Text preprocessing: 6 passed.
- Targeted total: 17 passed.

### Limitations
- Every sentence is currently treated as a candidate.
- Factuality classification is not implemented.
- Sentence splitting has known limitations around abbreviations and punctuation edge cases.

### Next action
- Run full regression suite.
- Implement claim extraction API endpoint.

---

## 5 December 2026: Final Regression Verification

**Status:** Passed

- Total tests: 40
- Passed: 40
- Failed: 0
- Execution time: 0.55 seconds

**Warning:**
- Starlette reports a deprecation warning concerning `httpx` in TestClient.
- Tests remain unaffected. Dependency compatibility review is pending.

**Next action:**
- Review staged changes and push the verified backend foundation.

---

## 6 December 2026: Claim Extraction API

**Status:** Implemented and verified

### Implementation
- Added `POST /api/v1/claims/extract`.
- Integrated the existing `ClaimExtractionService` through FastAPI dependency injection.
- Reused existing request and response schemas.
- Registered the claims router in the FastAPI application.
- Documented that extracted sentences are candidates, not confirmed factual claims.

### Tests
- Added API tests for claim extraction, validation and dependency injection.
- Full backend regression suite: 45 passed, 0 failed.
- Execution time: 0.89 seconds.

### Warning
- Existing Starlette deprecation warning concerning `httpx` and TestClient remains.
- No test failures.

### Limitations
- Claim extraction still treats every sentence as a candidate.
- Factuality classification and evidence retrieval are not implemented.

### Next action
- Begin database persistence design and implementation.

---

## 6 December 2026: Database Foundation

**Status:** Implemented and tested

### Implementation
- Added configurable SQLite database URL through Pydantic Settings.
- Added SQLAlchemy 2.x declarative Base.
- Implemented database engine creation and SQLite connection configuration.
- Added SQLAlchemy session factory.
- Added request-scoped `get_db()` dependency with guaranteed session cleanup.
- Added automatic parent-directory creation for file-backed SQLite databases.
- Confirmed local database files are excluded from Git.

### Tests
- Added five focused database tests covering connectivity, session creation, normal cleanup, exception cleanup and environment configuration override.
- Full backend regression suite: 50 passed, 0 failed.
- Execution time: 1.15 seconds.
- One existing Starlette deprecation warning remains.

### Limitations
- ORM models and relationships were not yet implemented at this stage.
- Alembic migrations are not configured.
- Document metadata and extraction runs are not persisted yet.

### Next action
- Design and implement ORM models and relationships.

---

## 6 December 2026: SQLAlchemy ORM Models and Relationships

**Status:** Implemented and tested
**Implementation commit:** `feat: add SQLAlchemy ORM models`

### Models implemented

Added five SQLAlchemy ORM models:

1. `Document`: Stores uploaded document metadata.
2. `DocumentPage`: Stores page-level extracted text.
3. `ExtractionRun`: Records an AI response processing run.
4. `RunDocument`: Links extraction runs to their source documents.
5. `Claim`: Stores sentence-level claim candidates and their original character offsets.

### Relationships
- Document ? DocumentPage: One-to-many.
- Document ? RunDocument: One-to-many.
- ExtractionRun ? RunDocument: One-to-many.
- ExtractionRun ? Claim: One-to-many.
- RunDocument acts as an association object connecting documents and extraction runs.

### Database constraints and configuration
- UUID primary keys with Python-side UUID generation.
- Unique document page numbers within each document.
- Unique claim indexes within each extraction run.
- Composite primary key on RunDocument.
- Check constraints for page numbers, counts, claim indexes and character offsets.
- UTC-aware Python timestamp defaults.
- SQLite foreign-key enforcement enabled through a SQLAlchemy connection event listener.

### Deletion design
- Documents use soft deletion rather than hard deletion.
- Document metadata and historical extraction records are preserved.
- Document page records can be removed independently.
- RunDocument associations, extraction runs and claims remain available for historical reference.
- File paths are cleared after physical file removal.
- No document deletion service was implemented as part of this milestone.

### Tests
- Added `backend/tests/test_models.py`.
- Tested model registration, UUID generation, relationships, association records and database constraints.
- Verified SQLite foreign-key enforcement.
- Verified historical record preservation during simulated document soft deletion.
- Full backend regression suite: 62 passed, 0 failed.
- Execution time: 2.61 seconds.

### Warning
- Existing Starlette deprecation warning concerning `httpx` and TestClient remains.
- No test failures.

### Limitations
- Alembic migrations are not configured.
- ORM models are not yet integrated into document or extraction persistence services.
- Database-backed document and extraction workflows are not implemented.
- Claim extraction still produces sentence-level candidates rather than confirmed factual claims.

### Next action
- Configure Alembic and create the initial database migration.
- Implement database persistence services.
- Integrate document ingestion and extraction workflows with the ORM.
- Add persistence and lifecycle integration tests.

### Commit
- Implementation commit: `feat: add SQLAlchemy ORM models`
- Documentation commit: Pending

---

## 6 December 2026: Alembic Migration Setup

**Status:** Implemented and tested

### Implementation
- Configured Alembic at the repository root.
- Connected Alembic to the existing SQLAlchemy declarative metadata.
- Added environment-based database configuration.
- Created the initial migration for the five existing ORM models.
- Verified migration upgrade, downgrade and re-upgrade using a temporary SQLite database.

### Limitations
- Application workflows are not yet integrated with database persistence.
- Document and claim lifecycle services remain pending.

### Next action
- Implement semantic evidence retrieval infrastructure and integrate database persistence.

---

## 7 December 2026: Semantic Evidence Retrieval

**Status:** Implemented, tested, committed and pushed.

### Implementation
- Integrated Ollama's `nomic-embed-text` embedding model.
- Implemented 768-dimensional embedding generation.
- Built page-aware text chunking with configurable chunk size and overlap.
- Integrated Qdrant for persistent vector storage and similarity search.
- Implemented document-level filtering, batch embedding, metadata validation and safe re-indexing.
- Added evidence retrieval orchestration connecting embeddings, chunking and vector storage.

### Validation
- Full backend regression suite: 94 passed, 0 failed.
- Indexed a real six-page PDF into 23 chunks.
- Executed four semantic retrieval smoke-test queries.
- Verified persistent Qdrant index recovery.
- Retrieval testing was qualitative, not a formal precision, recall or accuracy benchmark.

### Limitations
- Document and extraction workflows are not yet fully integrated with SQLAlchemy persistence.
- Claim-level evidence verification is not implemented.
- NLI-based classification and verdict generation are pending.
- Frontend and Chrome extension are pending.

### Git
- Semantic retrieval implementation committed and pushed to `origin/main`.
- Local smoke-test PDFs and Qdrant index excluded from Git.

### Next action
- Design and implement database-backed document ingestion and extraction workflows.
- Connect document processing with automatic Qdrant indexing.
- Integrate claim extraction with persisted extraction runs.
- Implement claim-level evidence verification.

---

## 13 December 2026: Architecture Documentation Audit

**Status:** Repository-grounded documentation added; no application code changed.

### Findings
- PDF and web evidence ingestion/retrieval are implemented and covered by the
  current backend tests.
- Claim extraction returns heuristic candidates and persists extraction runs;
  it does not establish factuality or verify claims.
- NLI verification, generation-provider integration, automatic revision,
  re-verification, UI, and Chrome extension are not implemented.
- The isolated benchmark completed smoke and CPU performance runs for pinned
  MiniLM and DeBERTa candidates. No labelled dataset was supplied, and provider
  calls were skipped because credentials were unavailable. No model was chosen.

### Validation
- Backend test suite: 293 passed, 1 existing deprecation warning.
- See [architecture documentation](architecture/README.md) for system
  boundaries, workflow status, ADRs, and unresolved decisions.


---

## 7 December 2026: M1 Persistent Evidence Management

**Status:** Implemented and tested

### Objective
Implement the persistent evidence-management foundation for VeriDoc: database-backed PDF ingestion, persistent page-level content, integrated Qdrant indexing, safe soft deletion, web-source ORM models for M2, and unified run-source associations.

### Models Introduced or Changed
- Added `WebSource` (`web_sources`) in `backend/app/models/web_source.py`: UUID primary key, `original_url`, `canonical_url`, `title`, `status`, `extraction_metadata` (JSON), `created_at`, non-empty URL check constraint.
- Added `WebPage` (`web_pages`) in `backend/app/models/web_source.py`: UUID primary key, `web_source_id` FK (`CASCADE`), `url`, `canonical_url`, `title`, `extracted_text`, `fetched_at`, `http_status`, `content_hash`, `extraction_metadata` (JSON), unique `(web_source_id, url)` constraint, URL non-empty check, and HTTP status bounds check (`100..599`).
- Updated `RunDocument` (`run_documents`) in `backend/app/models/extraction.py`: replaced composite PK with surrogate UUID `id`, made `document_id` nullable, added nullable `web_source_id` FK (`RESTRICT`), added `ck_run_documents_exactly_one_source` check constraint, and added unique constraints for `(run_id, document_id)` and `(run_id, web_source_id)`.

### PDF Persistence & Qdrant Integration
- Updated `DocumentService` (`backend/app/services/document_service.py`) to accept `db: Session` and `retrieval_service: EvidenceRetrievalService`.
- `ingest_document` validates, extracts pages, saves the PDF file, flushes `Document` and `DocumentPage` rows, indexes pages into Qdrant (`EvidenceRetrievalService.index_pages`), commits SQL, and returns `DocumentUploadResponse`.
- Added `reindex_document` to re-index persisted `DocumentPage` records from SQL (source of truth) into Qdrant using deterministic `uuid5` point IDs and stale-chunk cleanup.
- Updated `backend/app/api/routes/documents.py` to inject `get_db` and request-scoped `get_evidence_retrieval_service()` (closing Qdrant resources in `finally`).

### Failure Handling & Lifecycle
- Implemented explicit compensation in `_compensate_failed_ingestion`: DB flush/commit failures or Qdrant indexing failures roll back SQL, delete newly stored files, and remove newly indexed vectors (when applicable), logging any compensation failures at `ERROR` level.
- Re-indexing failures record `status = "index_failed"` on `Document` in SQL and raise `DocumentIndexingError`.
- Soft deletion (`delete_document`) removes Qdrant vectors, deletes the stored file (treating an already-missing file idempotently with a warning), sets `Document.status = "deleted"`, clears `file_path`, and clears `DocumentPage` rows while preserving `Document`, `RunDocument`, `ExtractionRun`, and `Claim` records.

### Migration Changes
- Added Alembic revision `dd11518b09d4` (`alembic/versions/dd11518b09d4_add_web_sources_and_extend_run_documents.py`): creates `web_sources` and `web_pages`, rebuilds `run_documents` with surrogate `id` and `web_source_id` while preserving existing `(run_id, document_id)` rows, and supports downgrade back to `26750b349ac2`.

### Tests & Results
- `backend/tests/test_m1_web_models_and_migrations.py`: 4 passed (web models, constraints, `RunDocument` source associations, Alembic upgrade/downgrade/re-upgrade with data preservation).
- `backend/tests/test_m1_persistence_and_lifecycle.py`: 10 passed (DB-backed ingestion, Qdrant indexing/retrieval, deterministic re-indexing, extraction/storage/DB/Qdrant failure compensation, `index_failed` status, observable cleanup errors, soft deletion with historical integrity).
- Full backend suite (`backend/tests`): 108 passed, 0 failed, 1 existing Starlette `httpx` deprecation warning in 12.07s.

### Known Limitations
- URL fetching, website crawling, NLI verification, and claim-run persistence endpoints are out of scope for M1.
- No re-indexing HTTP endpoint is exposed yet (implemented at the `DocumentService` layer).
- On Windows, FastAPI `TestClient` tests require running outside the terminal sandbox due to `socketpair` restrictions.

---

## 27 December 2026: P0 Arithmetic Operand Binding Fix

**Status:** Implemented, tested, committed, and pushed.
**Commit:** `3fd87b1d4ec4b205adcd7f5332aa48838cc3d343` (`fix(arithmetic): prevent invalid operand binding`)
**Author Date:** `2026-12-27 23:00:30 +0530`

### Problem Statement
The arithmetic reasoning layer could bind an invalid numeric token from a claim (specifically the day component of a calendar date) to a comparative operator, skip an incompatible percentage operand, and emit a fabricated contradiction.

### Original Failure Example (`KR-N2`)
Claim: *"Across Kestrel Robotics' three operating sites as of January 1, 2026, more than 70% of the company's 642 active personnel are based at the Portland headquarters."*

- **Before P0 (Exp02 baseline `c900354`):** Both MiniLM and DeBERTa FP32 produced `CONTRADICTED` via `ARITHMETIC_CONTRADICTION DET=1.0 > 642.0->CONTRADICTED` (right label for the wrong reason).
- **After P0 (verified replay):** The fabricated `1.0 > 642.0` contradiction is eliminated. MiniLM returns `INSUFFICIENT_EVIDENCE` (`All retrieved evidence was neutral toward the claim.`); DeBERTa FP32 returns `INSUFFICIENT_EVIDENCE` (`Entailment was predicted but withheld by a deterministic guard (NUMERIC_QUANTITY_NOT_IN_EVIDENCE); no trusted support remains.`).

### Root Cause
Operand selection scanned past incompatible operands (such as percentages) and did not exclude numeric tokens overlapping calendar date spans or crossing clause separators.

### Implementation Changes
- `backend/app/services/claim_reasoning.py`: 62 lines modified (`+53/-9`) to add date-span exclusion, immediate-next-operand selection, clause-separator checks, percentage-of-whole safeguards, unit mismatch safeguards, and conservative abstention when arithmetic cannot be established.
- `backend/tests/test_claim_reasoning.py`: 355 lines added covering operand-binding regression scenarios.
- **Design rationale:** Immediate operand binding avoids pairing a comparative operator with an unrelated later quantity; percentage arithmetic remains unsupported and abstains conservatively rather than guessing a base/whole.
- **Unchanged components:** NLI models, weights, thresholds, retrieval configuration, and `backend/app/services/pdf_extractor.py` (protected SHA-256 unchanged: `67D978C1A87E3654D2B9FF06D1149FC304DD7443FEDCDEB70FB227AEFC3DCFEB`).

### Validation
- Historical targeted P0 report: 136 targeted tests passed.
- Current session verification: full targeted suite (`222 passed, 2 warnings in 5.12s`) and full backend suite (`727 passed, 8 skipped, 2 warnings in 20.23s`).

---

## 27 December 2026: P1 Coordination and Claim Decomposition Fix

**Status:** Implemented, tested, committed, and pushed.
**Commit:** `9e8899b60006d308fb03bca396fb92b00dc1d302` (`fix(decomposer): constrain unpunctuated coordination checks`)
**Author Date:** `2026-12-27 23:19:25 +0530`

### Problem Statement
`_has_unresolved_coordination()` in `backend/app/services/claim_decomposer.py` generated a false `decomposition_limitation` flag for unpunctuated condition coordination, downgrading an otherwise supported claim (`SB-S1`) to `INSUFFICIENT_EVIDENCE`.

### Original Failure Example (`SB-S1`)
Claim: *"In 10-liter continuous stirred-tank bioreactors operated at 68°C and pH 8.0, CascPET-4M-DS achieved 91.4% ± 1.8% conversion of post-consumer amorphous PET film into TPA within 14 hours."*

- **Root cause:** For the unpunctuated `and` between `68°C` and `pH 8.0`, the right-hand check scanned across the comma boundary and borrowed the main-clause predicate `achieved`, misclassifying two coordinated experimental conditions as unresolved clause-level coordination.
- **Adversarial gap found during review:** An earlier draft that split blindly on `[,;]` returned an empty right conjunct for parenthetical interruptions immediately following an unpunctuated coordinator (e.g., *"The enzyme was purified and, after additional processing, characterized."*), creating a false negative.

### Implementation Approach
- `backend/app/services/claim_decomposer.py`:
  - Extended `_CUE_RE` with optional `(?P<after_punct>,)?` to detect commas immediately after a coordinator.
  - In `_has_unresolved_coordination()`, constrained unpunctuated coordinators to their local conjunct up to the next `[,;]` boundary, while skipping a single parenthetical interruption opened immediately after the coordinator so the resumed predicate/clause is still checked conservatively.
  - Punctuated coordinators (e.g., `, and ...`) retain full right-side inspection.
- `backend/tests/test_claim_decomposer.py`:
  - Added regression tests covering `SB-S1`, coordinated prepositional objects, participial modifiers, shared-subject coordinated predicates, parenthetical interruptions (`purified and, after additional processing, characterized`), genuine independent clauses, `SB-S2`, `VM-P1`, compound-claim splitting, and empty/malformed inputs.
  - Both parenthetical-interruption tests failed before the final fix and pass after it.

### Validation
- Baseline targeted suite (before parenthetical fix): `215 passed, 2 warnings in 3.72s`.
- Pre-fix `test_claim_decomposer.py` (after adding Section 6 matrix): `2 failed, 72 passed in 0.38s` (both failures were parenthetical interruptions).
- Post-fix targeted suite (`test_claim_decomposer.py`, `test_claim_extraction.py`, `test_claim_reasoning.py`, `test_arithmetic_precedence.py`, `test_verdict_aggregation.py`, `test_verification_pipeline.py`): `222 passed, 2 warnings in 5.12s`.
- Full backend suite (`backend/.venv/Scripts/python.exe -m pytest -q`): `727 passed, 8 skipped, 2 warnings in 20.23s`.

### SB-S1 Before / After (DeBERTa FP32)
| Stage | Exp02 Baseline (`c900354`) | Replay (`9e8899b`, P0+P1) |
|---|---|---|
| `decomposition_limitation` | Present | `None` |
| DeBERTa entailment | `0.9680` | `0.9680` |
| DeBERTa contradiction | `0.0071` | `0.0071` |
| DeBERTa neutral | `0.0249` | `0.0249` |
| Final verdict | `INSUFFICIENT_EVIDENCE` | `SUPPORTED` |

### Isolated 60-Claim Historical Benchmark Replay (Exp02 Baseline vs P0+P1)
Replayed with `benchmarks/scripts/run_exp02_full_pipeline.py --mode full` into `benchmarks/results/2026-12-27_p1_coordination_replay/` against the isolated Qdrant copy (`benchmarks/scratch/exp02_qdrant_copy`), frozen dataset SHA-256 `b53e578119d94080bc70fa95a59d29184cfae8b6413a18d20f0df4775c93bc9d`, and unchanged `experimental_m1_6` thresholds. The original Exp02 artifacts in `benchmarks/results/2026-12-27_exp02_full_pipeline/` were not modified.

| Model | Metric | Exp02 Baseline (`c900354`) | Replay (`9e8899b`, P0+P1) |
|---|---|---:|---:|
| MiniLM (`cross-encoder/nli-MiniLM2-L6-H768`) | Correct | 29/60 | 28/60 |
| MiniLM | Accuracy | 48.33% | 46.67% |
| MiniLM | Macro-F1 | 46.96% | 45.04% |
| DeBERTa FP32 (`Xenova/DeBERTa-v3-base-mnli-fever-anli`) | Correct | 38/60 | 38/60 |
| DeBERTa FP32 | Accuracy | 63.33% | 63.33% |
| DeBERTa FP32 | Macro-F1 | 61.74% | 62.50% |

- **Verdict transitions (vs Exp02 baseline):**
  - MiniLM (1 transition): `KR-N2` `CONTRADICTED → INSUFFICIENT_EVIDENCE` (from P0 removing the fabricated `1.0 > 642.0` contradiction).
  - DeBERTa FP32 (2 transitions): `KR-N2` `CONTRADICTED → INSUFFICIENT_EVIDENCE` (from P0), and `SB-S1` `INSUFFICIENT_EVIDENCE → SUPPORTED` (from P1).
  - Note: DeBERTa net accuracy stayed `38/60 (63.33%)` because this replay evaluates `HEAD` (containing both P0 and P1) against the pre-P0 Exp02 baseline (`c900354`); P1's isolated effect is `SB-S1: INSUFFICIENT_EVIDENCE → SUPPORTED` (+1 claim, `macro_f1: 0.6174 → 0.6250`).
- **Limitation-flag diffs:** Exactly 1 across all 60 claims for both models (`SB-S1`: limitation removed). `SB-S2` and `VM-P1` retained their conservative limitations.
- **Evidence parity & document isolation:** `60/60` exact evidence trace parity (zero evidence diffs); `0` cross-document source mismatches (normalized UUID check).
- **Safety metrics (DeBERTa FP32):** `false_supported`: `0/39`, `false_contradicted`: `2/39`, `correct_insufficient`: `17/18`.

### Methodological Qualification & Known Limitations
These results are based on a fixed 60-claim synthetic benchmark derived from three documents. They are benchmark-specific and do not establish generalization to unseen real-world documents.

- P1 was developed in response to the `SB-S1` failure, so the `SB-S1` verdict recovery is targeted regression evidence rather than independent generalization evidence.
- `_has_unresolved_coordination()` remains a deterministic regex heuristic (not a full syntactic parser); nested parenthetical interruptions or multi-clause constructions beyond a single leading parenthetical comma remain conservative/unhandled.
- `SB-S2` (neutral NLI scores on expressed/purified claim) and `VM-P1` (22 evidence windows rejected as not relevant) remain `INSUFFICIENT_EVIDENCE` for reasons outside P1 scope.
- Pre-existing unrelated local modifications (`backend/app/services/pdf_extractor.py`) and untracked benchmark/doc artifacts were left untouched and uncommitted.

### Future Work
- Address `VM-P1` evidence-relevance filtering and `SB-S2` retrieval/NLI coverage separately with dedicated evaluation sets.
- Build an independent, out-of-sample evaluation set beyond the 60 synthetic benchmark claims before making production reliability claims.
