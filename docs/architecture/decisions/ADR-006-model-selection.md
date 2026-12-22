# ADR-006: Model Benchmarking and Selection

- Status: Proposed
- Date: 13 December 2026
- Decision owner: Project maintainer

## Context

NLI and generation model choices affect verification quality, latency, memory,
cost, privacy, and provider dependence. No production model interface or
candidate should be selected from model size or speed alone.

## Decision

Benchmark candidates before selecting a production model. Keep this ADR
**Proposed** until a representative labelled quality evaluation and provider
availability/cost review are complete and reviewed by the project maintainer.
Current candidates are experiments, not approved production selections.

## Alternatives Considered

- Select the fastest model from smoke/performance tests.
- Accept published benchmark scores without evaluating VeriDoc data.
- Freeze a provider/model interface before measuring quality and resource use.

## Rationale

The current benchmark includes CPU timing and three unlabelled smoke cases,
but no labelled evaluation dataset. Those measurements establish that the
candidates load and provide a local performance baseline; they do not
establish which model best verifies VeriDoc claims.

## Consequences

- Collect and version a representative, held-out set of claim/evidence pairs.
- Evaluate accuracy, macro-F1, per-class precision/recall, and error patterns
  alongside latency and memory.
- Check current model IDs, provider availability, free-tier terms, privacy
  terms, and billing requirements before live provider evaluation.
- Do not approve a model or freeze production interfaces in this ADR until
  results and trade-offs have been reviewed.

## Implementation Status

The isolated benchmark pins these NLI snapshots:

- MiniLM: `cross-encoder/nli-MiniLM2-L6-H768`,
  revision `b95119ce93d3e065de6214e38cd4a97b0f2f2c6d`.
- DeBERTa-v3-small: `cross-encoder/nli-deberta-v3-small`,
  revision `fa2804872c3b4bd748f38c0185cc85775361e735`.

The benchmark records both as completed CPU smoke/performance runs. It
provides no labelled quality metrics because no dataset was supplied. Provider
candidates in `benchmarks/config/provider_candidates.json` are Groq
`openai/gpt-oss-120b` and Gemini `gemini-4-hydrogen`; live availability and
free-tier access are unknown because credentials were absent and no requests
were sent. The pinned NLI repositories were downloaded and loaded during the
12 December 2026 benchmark run; that confirms access at that time, not
continued availability. No model has been selected.

The final cached CPU run used eight intra-op threads, three warm-ups, and 20
single-pair timing repeats:

| Candidate | p50 latency | p95 latency | Peak process RSS |
|---|---:|---:|---:|
| MiniLM | 106.79 ms | 137.35 ms | 669.62 MB |
| DeBERTa-v3-small | 390.56 ms | 465.24 ms | 1,187.65 MB |

These are small, hardware-specific performance samples, not quality scores.
No accuracy, macro-F1, or per-class metrics can be reported without labelled
VeriDoc evaluation data. The [benchmark README](../../../benchmarks/README.md)
documents how to reproduce the runs and regenerate local result files.

## Related Decisions

- [ADR-002: Independent Verification Engine](ADR-002-verification-independence.md)
- [ADR-004: Provider-Agnostic Generation Architecture](ADR-004-provider-agnostic-design.md)
- [ADR-005: Zero-Cost V1 Constraint](ADR-005-zero-cost-constraint.md)
