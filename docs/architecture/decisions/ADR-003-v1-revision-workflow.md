# ADR-003: V1 Automated Revision Workflow

- Status: Accepted
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

Verification should help users act on unsupported or contradicted claims while
ensuring that a generated correction does not bypass independent review.

## Decision

The V1 primary path is automated API revision: capture an external answer,
extract claims, retrieve evidence, independently verify, request a revision
for unsupported claims, then run the full verification pipeline over the
revised answer. The fallback is a ready-to-copy correction prompt, manual
resubmission, and the same full re-verification.

## Alternatives Considered

- Stop after presenting the initial verification results.
- Automatically revise without verifying the new answer.
- Make manual correction the only workflow.
- Let VeriDoc generate a new answer as a chatbot.

## Rationale

Automated revision is the target convenience path, while mandatory
re-verification preserves the product's independent-verification boundary.
Manual resubmission is a fallback when provider calls are unavailable or
undesired.

## Consequences

- Revision is not complete when a provider returns text; it is complete only
  after independent re-verification.
- Provider failure, malformed output, or verifier failure must be explicit and
  must not produce a success-shaped result.
- Manual fallback still requires evidence, feedback, resubmission capture, and
  a new verification run.
- Maximum attempts, stop conditions, and acceptance thresholds remain pending.

## Implementation Status

The current API exposes document and web evidence operations plus claim
extraction. It does not orchestrate an end-to-end verification run, call a
generation provider, re-verify revised answers, build correction prompts, or
deliver reports. See [V1 workflows](../v1-workflow.md).

## Related Decisions

- [ADR-001: VeriDoc Product Identity](ADR-001-product-identity.md)
- [ADR-002: Independent Verification Engine](ADR-002-verification-independence.md)
- [ADR-004: Provider-Agnostic Generation Architecture](ADR-004-provider-agnostic-design.md)
- [ADR-005: Zero-Cost V1 Constraint](ADR-005-zero-cost-constraint.md)
