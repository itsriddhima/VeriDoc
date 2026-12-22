# VeriDoc

**Know what your AI can actually prove.**

VeriDoc's goal is to independently evaluate AI-generated answers against
user-provided evidence. External AI platforms generate answers; VeriDoc is
intended to assess claims and show the evidence behind each result. It is not a
chatbot or a document question-answering assistant.

## V1 product scope

The target V1 workflow captures an answer from an external AI platform, extracts
claims, retrieves relevant evidence, verifies claims independently, and
optionally requests a revision from a replaceable generation provider. The
revised answer must be verified again. A copy-ready correction prompt and
manual resubmission are the fallback.

This is the intended product workflow, not a description of fully shipped
functionality. The current repository does not yet contain an NLI verifier,
generation-provider integration, revision orchestration, frontend, or Chrome
extension.

## Current implementation

The backend currently provides PDF and public web-source ingestion, local
persistence and indexing, source-scoped evidence retrieval, and claim-candidate
extraction. Claim extraction is heuristic: it does not determine whether a
sentence is factual or verify it. Current implementation and test status are
maintained in the [architecture documentation](docs/architecture/README.md).

## Intended component architecture

1. **Backend/API:** Python, FastAPI, SQLAlchemy, SQLite, Ollama embeddings, and
   local Qdrant storage.
2. **Frontend:** Planned; no frontend application is present in this repository.
3. **Browser extension:** Planned; no Chrome extension is present in this
   repository.

## Vision

Make AI-generated information more transparent, verifiable, and accountable
through evidence-grounded verification.
