# VeriDoc

**Evidence-grounded verification for AI-generated answers.**

VeriDoc is an independent verification system that evaluates claims in
AI-generated responses against user-provided documents. Rather than
generating another answer, it extracts verifiable claims, retrieves
relevant evidence, and assesses whether that evidence supports or
contradicts each claim.

> **Project status:** Active development. Evaluation results below are
> from controlled synthetic experiments, not real-world or production
> evaluations.

## Why VeriDoc?

AI-generated responses can contain unsupported statements, incorrect
details, and contradictions. Semantic similarity alone cannot establish
whether a source actually supports a claim.

VeriDoc combines evidence retrieval, natural language inference (NLI),
and deterministic checks to make verification more traceable and
conservative.

## How it works

``` mermaid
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

### Verification verdicts

  -----------------------------------------------------------------------
  Verdict                             Meaning
  ----------------------------------- -----------------------------------
  `SUPPORTED`                         The available evidence supports the
                                      claim.

  `CONTRADICTED`                      The available evidence conflicts
                                      with the claim.

  `INSUFFICIENT_EVIDENCE`             The available evidence is not
                                      sufficient to establish support or
                                      contradiction.
  -----------------------------------------------------------------------

Verdicts describe consistency with the selected documents. They do not
establish universal factual truth. `INSUFFICIENT_EVIDENCE` does not mean
that a claim is false.

## Core capabilities

-   PDF document ingestion and page-aware text extraction.
-   Claim extraction from submitted AI-generated answers.
-   Semantic evidence retrieval using embeddings and Qdrant.
-   Evidence relevance assessment and focused evidence windows.
-   NLI-based claim--evidence assessment.
-   Deterministic checks for selected numerical, negation, and
    arithmetic cases.
-   Claim-level verdicts and document-scoped retrieval.

## Technology

  Layer              Technology
  ------------------ -----------------------------
  Language and API   Python, FastAPI
  Persistence        SQLite, SQLAlchemy, Alembic
  Vector retrieval   Qdrant
  Embeddings         Ollama, `nomic-embed-text`
  NLI inference      MiniLM, ONNX Runtime
  PDF extraction     pypdf

## Synthetic evaluation

VeriDoc has been evaluated in two separate controlled synthetic
experiments. These results must not be interpreted as real-world
accuracy or production performance.

### 1. Model-level benchmark

  Metric                                   Result
  ---------------------------------- ------------
  Accuracy                             **85.22%**
  Macro-F1                             **83.58%**
  False entailment rate                     0.55%
  Neutral overcommitment                   12.17%
  Expected calibration error (ECE)         0.0693

This experiment measures model-level behavior on its synthetic
evaluation benchmark. It is not an end-to-end VeriDoc score.

### 2. Full-pipeline benchmark

The end-to-end pipeline was evaluated on **60 claims across 3 synthetic
documents**.

  Metric                         Result
  ------------------------- -----------
  Accuracy                    **46.7%**
  Macro-F1                    **44.6%**
  False supported rate               0%
  False contradicted rate         10.3%
  Correct abstention rate         88.9%

Expected claim distribution:

  Label                     Claims
  ----------------------- --------
  Supported                     21
  Contradicted                  21
  Insufficient evidence         18
  **Total**                 **60**

**Interpretation:** The pipeline is conservative and often abstains when
evidence is unclear, but it also misses supported and contradicted
claims. The synthetic evaluation exposed weaknesses in retrieval,
numerical/table handling, and compound-claim decomposition. The
benchmark is small and controlled; broader independent evaluation is
still needed.

The model-level and full-pipeline results measure different experiments
and must not be compared as though they were the same task.

## Local setup

### Prerequisites

-   Python 3.11
-   [Ollama](https://ollama.com/)
-   [Qdrant](https://qdrant.tech/) local storage support

### Prepare the embedding model

``` bash
ollama pull nomic-embed-text
```

Start Ollama and ensure the model is available before running
verification.

### Install and run

Create and activate a Python virtual environment, install the
dependencies from the backend's dependency manifest, configure the local
database and vector-store settings, and start the FastAPI application
using the ASGI entry point configured in the repository.

The exact dependency-manifest path and ASGI module should be taken from
the current repository configuration.

When running locally, FastAPI's interactive API documentation is
typically available at:

``` text
http://localhost:8000/docs
```

## API

The backend exposes document-management and verification operations:

  ----------------------------------------------------------------------------
  Method                  Endpoint                     Purpose
  ----------------------- ---------------------------- -----------------------
  `POST`                  `/documents`                 Upload and index a
                                                       document

  `POST`                  `/verify`                    Verify an AI-generated
                                                       answer against selected
                                                       evidence

  `DELETE`                `/documents/{document_id}`   Delete an indexed
                                                       document
  ----------------------------------------------------------------------------

Consult the running OpenAPI documentation for the current request
schemas, response models, and error details.

## Engineering principles

-   **Independent verification:** The verifier is separate from the
    system that generated the answer.
-   **Evidence before verdicts:** Claims should be assessed against
    retrieved source passages, not similarity scores alone.
-   **Conservative decisions:** Abstain when evidence does not justify a
    stronger verdict.
-   **Traceability:** Preserve the relationship between claims,
    evidence, and source documents.
-   **Isolation:** Keep retrieval scoped to the documents selected for
    verification.
-   **Testable components:** Keep extraction, retrieval, inference, and
    verdict logic separable.

## Limitations

Current synthetic evaluation indicates areas that need further work:

-   Retrieval can include irrelevant evidence or miss useful passages.
-   Compound claims are not always decomposed reliably.
-   PDF table and numerical extraction remain challenging.
-   Conservative NLI decisions can lead to excessive abstention.
-   The current benchmark is too small to establish generalization to
    real-world documents.

## Roadmap

-   Improve PDF layout and table extraction.
-   Strengthen compound-claim decomposition.
-   Improve evidence retrieval, reranking, and window selection.
-   Expand numerical and multi-passage reasoning.
-   Compare and evaluate alternative NLI models.
-   Build a browser-based verification interface and explore
    browser-extension integration.
-   Expand evaluation with larger, independently annotated datasets.

## Research foundations

Relevant work informing the problem space:

-   [FEVER: a Large-scale Dataset for Fact Extraction and
    VERification](https://aclanthology.org/N18-1074/)
-   [Evidence Retrieval is Almost All You Need for Fact
    Verification](https://aclanthology.org/2024.findings-acl.551/)
-   [From Relevance to Utility: Evidence Retrieval with Feedback for
    Fact
    Verification](https://aclanthology.org/2023.findings-emnlp.422/)
-   [Evidence Retrieval for Fact Verification using Multi-stage
    Reranking](https://aclanthology.org/2024.findings-emnlp.428/)
-   [RAGTruth](https://aclanthology.org/2024.acl-long.585/)
-   [ARES](https://arxiv.org/abs/2311.09476)
-   [RAGChecker](https://arxiv.org/abs/2408.08067)

These papers provide research context; their methods should not be
assumed to be implemented in VeriDoc unless reflected in the code.

## Contributing

Contributions and technical discussions are welcome. For substantial
changes, open an issue describing the problem and proposed approach
before submitting a pull request.

## License

No license information is asserted here. Add this section once a license
has been selected and committed to the repository.
