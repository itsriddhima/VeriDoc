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

## Current State

| Component | Status |
|---|---|
| FastAPI foundation | Implemented |
| PDF upload and validation | Implemented and tested |
| PDF text extraction | Implemented and tested |
| File storage | Implemented and tested |
| Document retrieval and deletion | Implemented and tested |
| Sentence preprocessing | Implemented and tested |
| Claim identification | Pending |
| Claim extraction API | Pending |
| Database persistence | Pending |
| Evidence retrieval | Pending |
| Claim verification | Pending |
| Verification report | Pending |
| Chrome extension | Pending |

---

## Next Tasks

1. Verify Python environment.
2. Improve sentence segmentation edge cases.
3. Define claim response schema.
4. Implement factual claim identification.
5. Add claim extraction API.
6. Add unit and integration tests.
7. Implement evidence retrieval and verification.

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
- ORM models and relationships are not implemented.
- Alembic migrations are not configured.
- Document metadata and extraction runs are not persisted yet.

### Next action
- Design and implement ORM models and relationships.
