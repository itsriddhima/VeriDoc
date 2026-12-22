# VeriDoc V1 workflows

**Status date:** 13 December 2026

## Locked primary path: automated revision with full re-verification

This is the accepted product target. The current backend implements only
source ingestion/retrieval and claim-candidate extraction; the end-to-end path
below is not yet available.

| Step | Input → output | Owner | Current status / failure path |
|---|---|---|---|
| 1. Capture answer | Externally generated answer → VeriDoc submission | Planned browser extension or explicit client | No extension/UI or capture API integration |
| 2. Extract candidates | Answer text → ordered claim candidates with offsets | `ClaimExtractionService` | Partially implemented; heuristic output is not factuality classification |
| 3. Select sources and retrieve evidence | User-selected sources plus claim → ranked passages and provenance | Future run orchestration over `EvidenceRetrievalService` | PDF and web source-scoped retrieval exist; no claim-run orchestration/source association |
| 4. Independently verify | Claim plus evidence → supported/contradicted/insufficient-evidence result | Planned replaceable NLI verifier | Not implemented; no confidence threshold or verdict policy |
| 5. Request revision | Unsupported/contradicted claims, evidence, and feedback → provider request | Planned revision orchestrator and replaceable generation adapter | Not implemented; privacy/consent and provider error handling pending |
| 6. Validate revised output | Provider response → parsed revised answer or explicit failure | Planned orchestration/adapter boundary | Not implemented; output schema and safety checks pending |
| 7. Re-run the full pipeline | Revised answer → new candidates, retrieval, and independent verdicts | Same extraction/retrieval/verifier path | Required by product decision; not implemented |
| 8. Deliver results | Final answer plus claim-level evidence and statuses → user | Planned UI/extension/report API | Not implemented |

### Inputs and outputs

**Target inputs:** an answer generated elsewhere, user-selected PDF and/or web
sources, and revision settings approved by the user. **Target outputs:**
claim-level evidence and verdicts, a revised answer only after verification,
and provenance sufficient to inspect the supporting or contradicting passages.

The API currently accepts response text at `POST /api/v1/claims/extract`.
Extraction results are persisted, but the endpoint does not accept or associate
source IDs. Separate PDF and web-source retrieval APIs return evidence; no
service joins those results to persisted claim rows.

## Re-verification invariant

Every provider-revised answer must go through the complete independent path
again: extract candidates from the revised text, retrieve evidence from the
selected sources, and independently verify each candidate. The original
answer's verdicts must not be copied forward as final results. A failed
provider call, unparsable response, or failed re-verification must not be
presented as a verified correction.

This invariant is an accepted product decision, not a behavior currently
enforced by code.

## Fallback path: manual correction

1. Use the same claim/evidence/verification outputs as the automated path.
2. Build a copy-ready prompt containing the answer portions to correct,
   relevant evidence, and verification feedback.
3. Let the user copy the prompt and manually resubmit it to the external
   generation platform.
4. Accept the revised answer and run the complete extraction, retrieval, and
   independent verification path again.
5. Show a final report with evidence provenance and clear statuses.

No correction-prompt builder, clipboard UI, resubmission capture, or report
delivery implementation currently exists.

## Error paths and safe outcomes

- **No relevant evidence:** label the claim as unverified/insufficient
  evidence; absence of evidence must not be treated as contradiction.
- **Conflicting evidence:** retain the conflicting passages and avoid a
  confident verdict unless a reviewed policy resolves the conflict.
- **Retrieval failure:** report that verification could not complete; do not
  silently convert retrieval errors into “unverified” or “contradicted”.
- **Provider unavailable or rate-limited:** keep the original verification
  result, do not claim revision succeeded, and offer the manual fallback.
- **Invalid provider output:** reject it explicitly; do not skip full
  re-verification.
- **NLI failure:** do not reuse generation-provider judgment; fail verification
  explicitly or allow an approved manual path.
- **PDF extraction failure:** reject ingestion with an explicit error. OCR is
  not available.

Only the ingestion and retrieval failures in the current backend have
implemented handling. The workflow behaviors above are requirements for future
orchestration, not current API guarantees.

## Decisions still pending

No code or approved decision currently specifies:

- Maximum automated revision attempts.
- Confidence thresholds or calibrated decision boundaries.
- Exact stopping conditions (for example, all claims pass, no useful evidence,
  repeated non-improvement, or budget exhaustion).
- How to handle mixed or contradictory evidence and partial answers.
- Provider response schema, moderation, preservation checks, and evaluation.
- Whether/when source text and answer text may be sent to a provider, including
  user consent and data minimization.
- What happens when a provider or the local NLI model exceeds latency or memory
  budgets.
- Final report persistence, retention, and deletion behavior.

The ₹0 target is a constraint, not a guarantee of unlimited free API use.
Free-tier quotas and candidate-model availability remain unverified. See
[ADR-003](decisions/ADR-003-v1-revision-workflow.md),
[ADR-005](decisions/ADR-005-zero-cost-constraint.md), and
[ADR-006](decisions/ADR-006-model-selection.md).
