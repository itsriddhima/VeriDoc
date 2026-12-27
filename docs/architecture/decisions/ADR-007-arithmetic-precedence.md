# ADR-007: Same-Window Deterministic Arithmetic Precedence over NLI Entailment

> **Numbering note:** Existing repository ADRs occupy `ADR-001` through `ADR-006` (see [architecture index](../README.md#architecture-decision-records)). This decision is numbered `ADR-007` to preserve historical ADR identifiers without overwriting [ADR-001-product-identity.md](ADR-001-product-identity.md).

## 1. Title and Status

- **Title:** Same-Window Deterministic Arithmetic Precedence over NLI Entailment
- **Status:** Accepted (implemented in working tree; uncommitted at `b8d1847`)
- **Related Failure:** [VD-F001](../../engineering/FAILURE_ANALYSIS.md#vd-f001-arithmetic-contradiction-overridden-by-nli-entailment)
- **Related Evaluation:** [REGRESSION_HISTORY.md](../../evaluation/REGRESSION_HISTORY.md)

## 2. Date

2026-12-27

## 3. Context

VeriDoc combines probabilistic Natural Language Inference (`cross-encoder/nli-MiniLM2-L6-H768`) with deterministic arithmetic verification (`evaluate_arithmetic_claim` in [claim_reasoning.py](../../../backend/app/services/claim_reasoning.py)). Previously, `_combine_with_arithmetic` in [verification_pipeline.py](../../../backend/app/services/verification_pipeline.py#L249-L315) treated *every* disagreement between a deterministic arithmetic finding and a decisive NLI verdict as an unresolved `CONFLICTING_EVIDENCE` abstention.

## 4. Observed Failure

In the 2026-12-27 baseline evaluation (`N = 60`), claim **`SB-C4`** asked whether the projected minimum selling price of bio-recycled TPA (`$1.18/kg`) is lower than the Q1 2026 price of virgin petroleum-derived TPA (`$1.04/kg`).

- Deterministic arithmetic (`evaluate_arithmetic_claim`) proved `1.18 < 1.04` is **false** (`Verdict.CONTRADICTED`), grounded in window `win1_b20f327baf4a0ebf3b8ba153`.
- MiniLM NLI evaluated that **exact same window** and emitted `entailment = 0.956` (`contradiction = 0.025`, `neutral = 0.019`).
- `_combine_with_arithmetic` downgraded the result to `INSUFFICIENT_EVIDENCE` (`reason_code = CONFLICTING_EVIDENCE`, `effect = "conflict_with_nli"`).

Evidence: `benchmarks/results/2026-12-27_debugging_sprint/failures_trace.txt` (lines 319–328, local artifact).

## 5. Root Cause

`_combine_with_arithmetic` did not receive observation-level window provenance (`observations` or `policy`). Consequently, it could not distinguish:

1. A genuine **cross-window conflict** (window A entails the claim while arithmetic grounded in window B contradicts it), from
2. A **same-window NLI hallucination** (the exact same passage containing both operands triggered false NLI entailment).

Small NLI cross-encoders trained primarily on SNLI/MNLI reliably fail on numeric comparisons when both operands appear verbatim in the premise.

## 6. Alternatives Considered

| Alternative | Pros | Cons | Decision |
|---|---|---|---|
| **Always trust NLI** | Simple aggregation; no special cases | Discards mathematically provable contradictions (`SB-C4`) | Rejected |
| **Always trust deterministic arithmetic (both directions)** | Maximizes arithmetic authority | Risk of false `SUPPORTED` if a regex/parser bug agrees with a false premise while NLI detects negation/contradiction | Rejected |
| **Apply arithmetic contradiction precedence globally (any window)** | Fixes `SB-C4` with fewer checks | Silently overrides independent contradicting/entailing evidence from other document sections | Rejected |
| **Apply arithmetic contradiction precedence only when all decisive NLI entailment observations share `finding.window_id`** | Fixes same-window hallucinations while preserving multi-window conflict safety and zero false-support risk | Does not resolve multi-window disagreements or non-comparison math | **Selected** |

## 7. Selected Decision

Allow a grounded, deterministic arithmetic `Verdict.CONTRADICTED` finding to override an NLI `Verdict.SUPPORTED` outcome **only when** all decisive entailment observations (above `policy.effective_entailment_threshold`) originate from the exact same `window_id` as `finding.window_id`.

## 8. Implementation Details

- **File:** [verification_pipeline.py](../../../backend/app/services/verification_pipeline.py#L249-L302) (call site: [lines 658–664](../../../backend/app/services/verification_pipeline.py#L658-L664)).
- Added optional keyword arguments `observations: Sequence[WindowNLIObservation] = ()` and `policy: AggregationPolicy | None = None` to `_combine_with_arithmetic` (backward-compatible defaults).
- Computes `decisive_entailment_ids` from `observations` where `predicted_label is NLILabel.ENTAILMENT` and `scores.entailment >= policy.effective_entailment_threshold`.
- Overrides only when `decisive_entailment_ids and decisive_entailment_ids == {finding.window_id}`, returning:
  - `verdict = Verdict.CONTRADICTED`
  - `reason_code = ReasonCode.ARITHMETIC_CONTRADICTION`
  - `effect = "applied_over_same_window_nli"`

## 9. Safety Constraints

1. **Existing conflicts are never overwritten:** If `outcome.reason_code is ReasonCode.CONFLICTING_EVIDENCE`, return immediately (`"ignored_existing_conflict"`).
2. **Multi-window disagreements stay conservative:** If any decisive entailment observation comes from a different `window_id`, return `INSUFFICIENT_EVIDENCE` / `CONFLICTING_EVIDENCE`.
3. **Asymmetric override only:** Arithmetic `SUPPORTED` **never** overrides decisive NLI `CONTRADICTED` (prevents introducing false `SUPPORTED` verdicts).
4. **Backward compatibility:** Omitting `observations` or `policy` preserves the original conservative conflict behavior.

## 10. Tests

Regression test file: [test_arithmetic_precedence.py](../../../backend/tests/test_arithmetic_precedence.py) (5 tests, verified passing alongside 39 existing pipeline tests):

1. `test_arithmetic_contradiction_overrides_same_window_nli_entailment`
2. `test_arithmetic_contradiction_with_other_window_entailment_stays_conflict`
3. `test_existing_conflict_is_never_overwritten`
4. `test_arithmetic_support_never_overrides_decisive_nli_contradiction`
5. `test_combine_with_arithmetic_backward_compatible_defaults`

Test execution result (2026-12-27): **44 passed, 0 failed, 2 deprecation warnings** (`8.20s`).

## 11. Measured Results

Evaluated on the 60-claim synthetic diagnostic benchmark (`baseline` vs. `after_fix` at base commit `b8d1847`):

- Accuracy: `28/60` (`46.7%`) → `29/60` (`48.3%`), **+1.7 pp** (+1 claim).
- Macro-F1: `44.6%` → `46.5%`, **+1.9 pp**.
- `CONTRADICTED` precision / recall: `63.6%` / `33.3%` → `66.7%` / `38.1%`.
- False `SUPPORTED` rate: `0.0%` → `0.0%` (unchanged).
- False `CONTRADICTED` rate: `10.3%` → `10.3%` (unchanged).
- Fixed: `SB-C4`. Newly broken: `0`.
- P95 latency: `3,261.8 ms` → `4,608.6 ms` (+1,346.8 ms; see trade-offs below).

## 12. Trade-offs

- **Limited scope:** Only fixes 1 of 32 baseline failures. It does not address NLI weakness (13 failures), relevance filtering (6 failures), or dense retrieval misses (4 failures).
- **Arithmetic parser dependency:** Relies on `evaluate_arithmetic_claim` extracting the correct operands and operator from the grounded window; a parsing error on a single window could produce a false contradiction.
- **Latency observation:** Although the code change is O(number of observations) with negligible CPU cost, P95 latency rose from `3,261.8 ms` to `4,608.6 ms` in the `after_fix` run (mean latency dropped slightly: `2,660.6 ms` → `2,627.1 ms`). This is consistent with local CPU/Ollama variance across a single run (`N = 60`), not confirmed as a regression caused by `_combine_with_arithmetic`, but requires repeated timing runs to rule out.

## 13. Consequences

- Same-window false entailment hallucinations can no longer suppress mathematically disproven inequalities.
- All callers passing `observations` and `policy` benefit automatically; legacy callers remain safe and conservative.
- Every override is auditable via `reason_code = ARITHMETIC_CONTRADICTION` and `finding_effect = "applied_over_same_window_nli"`.

## 14. Future Reconsideration Conditions

Revisit this decision if:
- A false contradiction is ever traced to an operand-binding bug in `evaluate_arithmetic_claim`.
- A stronger NLI or neuro-symbolic verifier eliminates same-window arithmetic hallucinations.
- Multi-sentence or table-grounded arithmetic reasoning introduces findings spanning multiple `window_id` values.
