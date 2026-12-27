# VeriDoc architecture documentation

This directory records VeriDoc's intended V1 architecture separately from
features that are present in the repository. The implementation status is
grounded in the code and tests inspected on 13 December 2026; it is a snapshot,
not a guarantee that uncommitted work has shipped.

## Reading guide

| Document | Purpose |
|---|---|
| [Current architecture](ARCHITECTURE.md) | Implemented verification pipeline (`b8d1847` snapshot) and links to engineering/evaluation docs |
| [System architecture](system-architecture.md) | Components, data flow, storage boundaries, failure handling, and security gaps (13 Dec 2026 audit) |
| [V1 workflows](v1-workflow.md) | Locked automated-revision path and manual fallback, with current implementation gaps |
| [Implementation status](implementation-status.md) | Feature-by-feature status, evidence, and latest test result |

## Architecture decision records

ADRs explain decisions and preserve the alternatives and trade-offs. `Accepted`
means the architectural direction is agreed; it does not imply the feature is
implemented. `Proposed` means the decision still requires review.

| ADR | Decision | Status |
|---|---|---|
| [ADR-001](decisions/ADR-001-product-identity.md) | VeriDoc product identity | Accepted |
| [ADR-002](decisions/ADR-002-verification-independence.md) | Independent verification engine | Accepted |
| [ADR-003](decisions/ADR-003-v1-revision-workflow.md) | V1 revision workflow | Accepted |
| [ADR-004](decisions/ADR-004-provider-agnostic-design.md) | Provider-agnostic generation | Accepted |
| [ADR-005](decisions/ADR-005-zero-cost-constraint.md) | Zero-cost V1 constraint | Accepted |
| [ADR-006](decisions/ADR-006-model-selection.md) | Model benchmarking and selection | Proposed |
| [ADR-007](decisions/ADR-007-arithmetic-precedence.md) | Same-window deterministic arithmetic precedence over NLI entailment | Accepted *(uncommitted)* |

## Status vocabulary

Use implementation/decision status separately from test status:

- **Implemented:** Code exists for the described behavior.
- **Partially implemented:** Some pieces exist, but the stated capability is incomplete.
- **Planned:** Part of the intended V1 scope, but not implemented.
- **Proposed:** A decision or capability has not yet been approved.
- **Blocked:** Progress depends on an identified missing input or prerequisite.
- **Tested:** Relevant tests have passed; this describes validation, not
  implementation completeness.

The implementation-status table records implementation and validation
separately. An accepted ADR may describe a planned feature. Do not infer
deployment, production readiness, or completion from an ADR's status.

## Maintaining this documentation

1. Verify code, tests, configuration, and Git status before changing status claims.
2. Keep implementation status separate from product intent and decision status.
3. Cite the relevant module, route, model, migration, or test in status entries.
4. Record material architectural choices as a new sequential `ADR-NNN` with
   context, decision, alternatives, rationale, consequences, implementation
   status, and related decisions.
5. Mark superseded ADRs as `Superseded`, link the replacing ADR, and retain the
   old record rather than deleting it.
6. Update workflow and system documents when a decision changes how components
   interact; do not silently change a locked V1 decision.

The repository's historical
[engineering log](../engineering-log.md) remains chronological. Its current
snapshot should be reconciled with [implementation status](implementation-status.md)
when the implementation changes.
