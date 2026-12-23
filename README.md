# VeriDoc

**Evidence-grounded verification for AI-generated answers.**

> **Project status:** Active development  
> **Evaluation status:** Synthetic experiments only. No real-world or production-performance claims are made.

## Table of Contents

- [Overview](#overview)
- [Why VeriDoc](#why-veridoc)
- [How It Works](#how-it-works)
- [Verification Verdicts](#verification-verdicts)
- [Core Capabilities](#core-capabilities)
- [Technology Stack](#technology-stack)
- [Evaluation](#evaluation)
- [Local Setup](#local-setup)
- [API Overview](#api-overview)
- [Engineering Principles](#engineering-principles)
- [Current Limitations](#current-limitations)
- [Roadmap](#roadmap)
- [Research Foundations](#research-foundations)
- [Contributing](#contributing)
- [License](#license)

## Overview

- **VeriDoc** is an independent verification system for AI-generated answers.
- It evaluates claims against **user-provided evidence documents**.
- It does not generate another answer or act as a conventional RAG chatbot.
- Its purpose is to make claim-level verification more traceable and conservative.

## Why VeriDoc

- AI-generated responses can contain:
  - Unsupported statements.
  - Incorrect details.
  - Claims that conflict with the supplied source material.
- Semantic similarity alone cannot establish whether a source actually supports a claim.
- VeriDoc combines:
  - Evidence retrieval.
  - Natural Language Inference (NLI).
  - Deterministic checks for selected cases.
- The goal is to connect each verdict to inspectable source evidence.

## How It Works

```mermaid
flowchart TD
    A[User-provided documents] --> B[Document ingestion and text extraction]
    B --> C[Segmentation and embeddings]
    C --> D[Qdrant evidence index]
    E[AI-generated answer] --> F[Claim extraction]
    F --> G[Evidence retrieval]
    D --> G
    G --> H[Relevance assessment and evidence windowing]
    H --> I[NLI inference]
    I --> J[Deterministic reasoning]
    J --> K[Claim-level verdicts]
```

### Verification Pipeline

| Step | Component | Responsibility |
|---:|---|---|
| 1 | Document ingestion | Extract text and preserve page-level source context. |
| 2 | Segmentation and embeddings | Prepare document content for semantic retrieval. |
| 3 | Evidence index | Store searchable evidence representations in Qdrant. |
| 4 | Claim extraction | Identify claims in the submitted AI-generated answer. |
| 5 | Evidence retrieval | Retrieve candidate passages from the selected documents. |
| 6 | Relevance assessment | Filter and focus candidate evidence windows. |
| 7 | NLI inference | Assess the relationship between a claim and its evidence. |
| 8 | Deterministic reasoning | Apply selected numerical, negation, and arithmetic checks. |
| 9 | Verdict generation | Produce a claim-level assessment. |

## Verification Verdicts

| Verdict | Meaning |
|---|---|
| `SUPPORTED` | The available evidence supports the claim. |
| `CONTRADICTED` | The available evidence conflicts with the claim. |
| `INSUFFICIENT_EVIDENCE` | The available evidence is not sufficient to establish support or contradiction. |

**Interpretation Rules**

- Verdicts describe consistency with the selected documents.
- A verdict does **not** establish universal factual truth.
- `INSUFFICIENT_EVIDENCE` does **not** mean that a claim is false.
- Missing evidence must not be presented as proof of falsity.

## Core Capabilities

- **Document ingestion**
  - PDF upload and page-aware text extraction.
- **Claim processing**
  - Claim extraction from submitted AI-generated answers.
- **Evidence retrieval**
  - Semantic retrieval using embeddings and Qdrant.
  - Relevance assessment and focused evidence windows.
- **Claim assessment**
  - NLI-based claim–evidence assessment.
  - Deterministic checks for selected numerical, negation, and arithmetic cases.
- **Verification output**
  - Claim-level verdicts.
  - Document-scoped retrieval.

## Technology Stack

| Layer | Technology |
|---|---|
| Language and API | Python, FastAPI |
| Persistence and migrations | SQLite, SQLAlchemy, Alembic |
| Vector retrieval | Qdrant |
| Embeddings | Ollama, `nomic-embed-text` |
| NLI inference | MiniLM, ONNX Runtime |
| PDF extraction | pypdf |

## Evaluation

- Evaluation currently includes:
  - A controlled, synthetic model-level experiment.
  - A separate preliminary end-to-end diagnostic benchmark.
- All reported figures are from synthetic experiments.
- No real-world or production-performance claims are made.

### Model-Level Synthetic Benchmark

| Metric | Result |
|---|---:|
| Accuracy | **85.22%** |
| Macro-F1 | **83.58%** |

**Scope and Interpretation**

- These results describe the **MiniLM NLI component's model-level experiment**.
- They are **not** the accuracy or Macro-F1 of the complete VeriDoc system.
- The experiment used synthetic evaluation data and should not be interpreted as real-world performance.

### End-to-End Evaluation Status

| Item | Current Status |
|---|---|
| Evaluation size | 60 claims |
| Documents | 3 synthetic documents |
| Evaluation type | Preliminary end-to-end diagnostic benchmark |
| Reporting status | Internal diagnostic baseline, not a headline performance claim |
| Generalization | Not established |

**Known Areas Requiring Further Work**

- Evidence retrieval can return irrelevant passages or miss useful evidence.
- Numerical and table handling remain challenging.
- Compound-claim decomposition is not always reliable.
- Conservative NLI decisions can lead to excessive abstention.
- The current benchmark is too small and controlled to establish generalization to unseen or real-world documents.

**Next Evaluation Requirements**

- Larger, independently annotated datasets.
- Per-class performance reporting.
- Retrieval-quality measurement.
- Calibration analysis.
- Structured failure analysis.

## Local Setup

### Prerequisites

| Requirement | Purpose |
|---|---|
| Python 3.11 | Backend runtime |
| [Ollama](https://ollama.com/) | Local embedding-model runtime |
| [Qdrant](https://qdrant.tech/) | Vector storage and retrieval |

### 1. Prepare the Embedding Model

```bash
ollama pull nomic-embed-text
```

- Start Ollama.
- Ensure `nomic-embed-text` is available before running verification.

### 2. Install and Run the Backend

- Create and activate a Python virtual environment.
- Install dependencies from the backend's dependency manifest.
- Configure the local database and vector-store settings.
- Start FastAPI using the ASGI entry point configured in the repository.
- Use the current repository configuration for the exact dependency-manifest path and ASGI module.

### 3. Open API Documentation

- Local FastAPI documentation is typically available at:

```text
http://localhost:8000/docs
```

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload and index a document. |
| `POST` | `/verify` | Verify an AI-generated answer against selected evidence. |
| `DELETE` | `/documents/{document_id}` | Delete an indexed document. |

- Consult the running OpenAPI documentation for:
  - Request schemas.
  - Response models.
  - Validation rules.
  - Error details.

## Engineering Principles

| Principle | Engineering Requirement |
|---|---|
| Independent verification | Keep verification separate from the system that generated the answer. |
| Evidence before verdicts | Assess claims against retrieved source passages, not similarity scores alone. |
| Conservative decisions | Abstain when evidence does not justify a stronger verdict. |
| Traceability | Preserve the relationship between claims, evidence, and source documents. |
| Isolation | Scope retrieval to the documents selected for verification. |
| Testable components | Keep extraction, retrieval, inference, and verdict logic separable. |

## Current Limitations

- **Retrieval**
  - Candidate retrieval can include irrelevant evidence or miss useful passages.
- **Claim decomposition**
  - Compound claims are not always decomposed reliably.
- **PDF extraction**
  - Table structure and numerical content remain challenging.
- **Decision behaviour**
  - Conservative NLI decisions can lead to excessive abstention.
- **Evaluation**
  - The current benchmark is not sufficient to establish generalization to real-world documents.

## Roadmap

- [ ] Improve PDF layout and table extraction.
- [ ] Strengthen compound-claim decomposition.
- [ ] Improve evidence retrieval, reranking, and window selection.
- [ ] Expand numerical and multi-passage reasoning.
- [ ] Compare and evaluate alternative NLI models.
- [ ] Build a browser-based verification interface.
- [ ] Explore browser-extension integration.
- [ ] Expand evaluation with larger, independently annotated datasets.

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

- These references provide research context.
- Their methods should not be assumed to be implemented in VeriDoc unless reflected in the codebase.

## Contributing

- Contributions and technical discussions are welcome.
- For substantial changes:
  - Open an issue.
  - Describe the problem.
  - Explain the proposed approach.
  - Submit a pull request after discussion.

## License

- No license information is asserted here.
- Add the applicable license section once a license has been selected and committed to the repository.
