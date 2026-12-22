# ADR-002: Independent Verification Engine

- Status: Accepted
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

A generation model may produce plausible but unsupported or incorrect claims.
Having that same generation model decide whether its own answer is correct
would make verification dependent on the system being evaluated.

## Decision

Verification must be performed by an engine independent of the generation
provider. The generation provider may propose a revision but cannot assign or
approve the final verdict. A revised answer must pass independent verification
again.

## Alternatives Considered

- Ask the generation provider to self-check and return a verdict.
- Treat retrieved similarity as a correctness verdict.
- Use a separate NLI verifier against retrieved evidence.

## Rationale

Retrieval identifies candidate evidence, not truth. A replaceable NLI
verification component is the intended independent evaluation layer; its
quality and thresholds must be validated before production selection.

## Consequences

- Generation and verification have separate component boundaries and inputs.
- Similarity scores must not be presented as entailment or correctness
  probabilities.
- Missing evidence is insufficient evidence, not proof of contradiction.
- The verifier must run again after any answer revision.
- Calibration, confidence thresholds, and conflict handling remain undecided.

## Implementation Status

The backend implements semantic retrieval and candidate extraction only. No
NLI verifier or verdict policy was found. The benchmark directory contains
isolated CPU experiments but no production verifier. Labelled quality
evaluation is blocked by the lack of a suitable dataset.

## Related Decisions

- [ADR-001: VeriDoc Product Identity](ADR-001-product-identity.md)
- [ADR-003: V1 Automated Revision Workflow](ADR-003-v1-revision-workflow.md)
- [ADR-006: Model Benchmarking and Selection](ADR-006-model-selection.md)
