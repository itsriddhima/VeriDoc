# ADR-001: VeriDoc Product Identity

- Status: Accepted
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

Users need to distinguish independent answer verification from conversational
generation or document question answering. Product language and architecture
must preserve that boundary.

## Decision

VeriDoc is an independent AI-answer verification product. External AI
platforms generate answers; VeriDoc evaluates their claims against user
evidence and presents traceable results. VeriDoc is not a chatbot, PDF
chatbot, document QA assistant, or ChatGPT clone.

## Alternatives Considered

- Build a chatbot that answers questions from uploaded files.
- Generate answers and evaluate them inside one coupled model.
- Provide only document search without claim-level verification.

## Rationale

Keeping VeriDoc an evaluator preserves the product's independent role and
focuses the interface on claim-level evidence rather than conversation.

## Consequences

- Captured answers are inputs to verification, not prompts for VeriDoc to
  answer on its own.
- UI and API terminology should describe claims, evidence, and verification
  results.
- Product copy must distinguish the target workflow from functionality that is
  actually implemented.
- Claim extraction and retrieval alone do not constitute verification.

## Implementation Status

The current backend contains claim-candidate extraction and source-scoped
retrieval. It has no verifier, end-to-end verification report, frontend, or
extension. The root README and design-flow notes identify the distinction.
See [implementation status](../implementation-status.md).

## Related Decisions

- [ADR-002: Independent Verification Engine](ADR-002-verification-independence.md)
- [ADR-003: V1 Automated Revision Workflow](ADR-003-v1-revision-workflow.md)
