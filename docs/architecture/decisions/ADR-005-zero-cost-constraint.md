# ADR-005: Zero-Cost V1 Constraint

- Status: Accepted
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

VeriDoc targets ₹0 API expenditure for V1. Paid provider usage must not be
enabled without explicit user approval, and local inference/free-tier options
are preferred.

## Decision

Treat ₹0 API spend as a V1 target. Prefer local inference and provider free
tiers, respect quotas, and require explicit approval before any paid billing.
The target is not a promise that free services have unlimited capacity or
remain available.

## Alternatives Considered

- Depend on a paid hosted generation or verification service.
- Assume a provider's free tier is permanent and sufficient.
- Make API calls without a billing/consent gate.

## Rationale

Local-first components can reduce recurring API use, while replaceable
providers preserve the option to use a verified free tier when appropriate.
Cost constraints must remain explicit rather than hidden in implementation.

## Consequences

- The existing Ollama embedding provider and local Qdrant store fit the local
  inference/storage preference.
- Generation remains dependent on an unselected provider; free quotas,
  availability, and terms must be rechecked before a live test.
- Credentials must be supplied through a secure runtime mechanism, never
  committed or emitted in logs/results.
- The product needs explicit limits and failure paths for quota exhaustion.

## Implementation Status

The backend defaults to local Ollama embeddings and local Qdrant storage.
Generation-provider integration and billing controls are not implemented.
The benchmark harness skips provider calls without credentials and also
requires an explicit free-tier confirmation flag. The latest provider run was
skipped for missing credentials.

## Related Decisions

- [ADR-003: V1 Automated Revision Workflow](ADR-003-v1-revision-workflow.md)
- [ADR-004: Provider-Agnostic Generation Architecture](ADR-004-provider-agnostic-design.md)
- [ADR-006: Model Benchmarking and Selection](ADR-006-model-selection.md)
