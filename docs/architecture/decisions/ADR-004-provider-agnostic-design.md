# ADR-004: Provider-Agnostic Generation Architecture

- Status: Accepted
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

Provider availability, free-tier rules, model behavior, and prices can change.
V1 should not couple its workflow to one generation service or model.

## Decision

Generation providers and NLI models must be replaceable. Provider-specific
request/response handling belongs behind adapters; revision orchestration
must own shared policy. The generation adapter must not own verification.

## Alternatives Considered

- Hard-code one generation provider throughout the workflow.
- Combine provider calls and verification in one service.
- Use a provider's self-evaluation as the independent verifier.

## Rationale

Replaceable adapters support the zero-cost objective, allow benchmark-based
selection, and preserve the independent verification boundary.

## Consequences

- Shared request/output contracts and error mapping will be needed before
  production integration.
- Provider-specific model names, quotas, safety behavior, and JSON modes still
  require adapter-level validation.
- Switching providers does not remove the need for a fresh independent
  verification pass.
- No interface should be frozen from smoke/performance results alone.

## Implementation Status

No generation-provider adapter or NLI production interface exists in
`backend/app`. `benchmarks/scripts/run_providers.py` is an isolated synthetic
test harness, not a production adapter. Current candidate IDs are recorded in
the benchmark configuration; live availability and free-tier access are
unknown because no provider requests were made.

## Related Decisions

- [ADR-002: Independent Verification Engine](ADR-002-verification-independence.md)
- [ADR-003: V1 Automated Revision Workflow](ADR-003-v1-revision-workflow.md)
- [ADR-005: Zero-Cost V1 Constraint](ADR-005-zero-cost-constraint.md)
- [ADR-006: Model Benchmarking and Selection](ADR-006-model-selection.md)
