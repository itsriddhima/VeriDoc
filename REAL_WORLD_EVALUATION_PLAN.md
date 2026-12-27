# VeriDoc Real-World PDF Evaluation Plan

**Date:** 2026-12-27  
**Status:** Design specification (no documents collected or annotated yet)  
**Isolation Rule:** This benchmark is **strictly separate** from the existing 60-claim synthetic diagnostic dataset (`benchmark_claims.json`, SHA-256 `b53e5781...`). Never mix their metrics, tune thresholds on the test split, or overwrite historical synthetic archives.

---

## 1. Objectives & Design Principles

1. **Measure real-world end-to-end reliability** under messy typography, multi-column layouts, footnotes, cross-page references, embedded/borderless tables, and scanned/OCR noise.
2. **Prevent data leakage & overfitting:** Split strictly into:
   - **Dev / Calibration Split** (6 PDFs, ~120 claims) — allowed for threshold calibration, prompt/rule engineering, and error analysis.
   - **Frozen Held-Out Test Split** (14 PDFs, ~280 claims) — locked by SHA-256 manifest; evaluated only at milestone gates.
3. **Zero circular ground truth:** Never use VeriDoc's own predictions, confidence scores, or retrieval outputs to propose or confirm labels.
4. **Public-license & zero-PII corpus:** Use only publicly licensed, redistribution-permitted PDFs (SEC/EDGAR public filings, arXiv CC-BY papers, RFC/W3C/NIST docs, public legislation/regulatory PDFs, CC-BY government reports).

---

## 2. Proposed Corpus Composition (`20` Real PDFs, ~`400` Claims)

Target **20 manually verified claims per PDF** (`20 × 20 = 400` claims total): 16 digitally generated PDFs + 4 scanned/image-only PDFs requiring OCR.

| # | Document Category | Count | Digital / Scanned | Target Page Range | Representative Sources (Public) | Split |
|---|---|---:|---|---:|---|---|
| 1 | **Annual reports & financial filings** | 4 | 3 digital, 1 scanned (older archival filing) | 25–120 pp | Form 10-K / 20-F excerpts, public university/nonprofit audited annual reports | 1 dev / 3 test |
| 2 | **Research papers (multi-column, LaTeX)** | 4 | 4 digital | 10–25 pp | arXiv CC-BY papers (ML, biomedicine, climate) with results tables & footnotes | 1 dev / 3 test |
| 3 | **Technical documentation & specs** | 3 | 3 digital | 15–60 pp | NIST SP documents, IETF RFC PDFs, open-source API/security specs | 1 dev / 2 test |
| 4 | **Policy & regulatory documents** | 3 | 2 digital, 1 scanned | 15–80 pp | Public privacy policies, federal register rules, municipal bylaws | 1 dev / 2 test |
| 5 | **Table- & number-heavy reports** | 3 | 2 digital, 1 scanned | 10–40 pp | Census/BLS/WHO statistical briefs, ESG/emissions data disclosures | 1 dev / 2 test |
| 6 | **Multi-page cross-reference documents** | 3 | 2 digital, 1 scanned | 20–60 pp | Contracts/grants with definitions & appendices, technical standards with normative cross-refs | 1 dev / 2 test |
| **Total** | | **20** | **16 digital + 4 scanned** | **~300–1,000 pp** | | **6 dev / 14 test** |

### Why Include 4 Scanned PDFs?
Real users upload scanned leases, archived filings, and faxed/photocopied policies. Reporting **digital-only** and **scanned/OCR-only** slices separately prevents OCR errors from being hidden inside an aggregate score (and tracks whether OCR degrades retrieval vs. extraction vs. NLI).

---

## 3. Claim Taxonomy & Target Distribution

Every PDF receives **20 claims** balanced across verdicts and reasoning patterns (~400 total):

### By Ground-Truth Verdict
| Verdict | Per PDF | Total (`N = 400`) | Share | Definition |
|---|---:|---:|---:|---|
| `SUPPORTED` | 7 | 140 | 35.0% | Fully entailed by one or more cited evidence spans (including exact arithmetic directly derivable from document values). |
| `CONTRADICTED` | 7 | 140 | 35.0% | Directly refuted by one or more cited evidence spans (negation, exception, wrong entity/date/column, or mathematically false comparison). |
| `INSUFFICIENT_EVIDENCE` | 6 | 120 | 30.0% | Split evenly between `insufficient_relevant` (3/PDF: on-topic entity/metric, missing specific fact or upper/lower bound) and `unrelated_absent` (3/PDF: absent fact). |

### By Reasoning / Structural Tag (Non-Mutually-Exclusive Tags Tracked per Claim)
Each PDF must include at least:
- **Simple direct / paraphrased factual claims:** 5 claims
- **Numerical & comparative claims** (bounds like "exceeded X", ratios, % change, YoY direction): 4 claims
- **Table-derived claims** (single-cell lookup, row comparison, multi-row sum/difference, footnote adjustment): 4 claims
- **Compound multi-clause claims** (2–3 atomic facts, at least one mixed `SUPPORTED` + `CONTRADICTED` and one `SUPPORTED` + `INSUFFICIENT`): 3 claims
- **Cross-page evidence claims** (premise spans 2+ distinct pages, e.g., main body + appendix/footnote): 2 claims
- **Exception / negation / scope-bound claims** ("except", "unless", "excluding", date-bounded statements): 2 claims

*(Total = `5 + 4 + 4 + 3 + 2 + 2 = 20` claims per PDF.)*

---

## 4. Independent Ground-Truth & Evidence-Span Annotation Protocol

1. **Annotator workflow (blind to VeriDoc):**
   - Annotators read the **original PDF directly** (rendered pages, not `pypdf` output).
   - Claims are authored independently (no LLM generation using VeriDoc prompts; if an LLM is used for drafting candidate paraphrases, a human verifies and rewrites against the PDF).
   - **Dual annotation** on at least 25% of the corpus (5 PDFs / 100 claims) + **all** table, compound, and cross-page claims. Track **Cohen's κ** (target `κ ≥ 0.80` on 3-way verdict before locking the test split). Disagreements go to a third adjudicator; genuinely ambiguous claims are flagged `AMBIGUOUS_EXCLUDED` and excluded from primary scoring.
2. **Required JSONL Annotation Schema** (compatible with VeriDoc's evaluation harness while stored separately under `benchmarks/datasets/real_world_v1/`):

```json
{
  "claim_id": "RW-FIN01-007",
  "split": "test",
  "doc_id": "FIN01",
  "doc_type": "annual_report",
  "pdf_mode": "digital",
  "pdf_sha256": "<sha256>",
  "claim_text": "Operating cash flow minus capital expenditures exceeded $80 million in FY2024.",
  "expected_verdict": "CONTRADICTED",
  "insufficient_subtype": null,
  "tags": ["numerical_comparative", "table_derived", "cross_page"],
  "evidence_spans": [
    {
      "span_id": "E1",
      "page_number": 42,
      "kind": "table_cell",
      "table_ref": "Consolidated Statements of Cash Flows",
      "row_label": "Net cash provided by operating activities",
      "col_header": "FY2024 ($M)",
      "exact_quote": "94.1",
      "bbox": [72.1, 310.4, 520.3, 324.8]
    },
    {
      "span_id": "E2",
      "page_number": 42,
      "kind": "table_cell",
      "table_ref": "Consolidated Statements of Cash Flows",
      "row_label": "Purchases of property and equipment",
      "col_header": "FY2024 ($M)",
      "exact_quote": "(15.8)",
      "bbox": [72.1, 340.0, 520.3, 354.2]
    }
  ],
  "reasoning_note": "94.1 - 15.8 = 78.3, which does not exceed 80.0.",
  "annotator_ids": ["ann_a", "ann_b"],
  "adjudicated": false,
  "schema_version": "1.0"
}
```

3. **Zero-Circularity Safeguards:**
   - Do **not** include VeriDoc outputs in annotation sheets.
   - Store `evidence_spans[].exact_quote` and `page_number` so retrieval recall, table extraction fidelity, and **non-accidental provenance accuracy** (did the winning cited window overlap the gold span?) can be scored automatically — catching bugs like `KR-N2` (`1.0 > 642.0`).

---

## 5. Metrics, Reporting & Slice Requirements

Always report the following on `real_world_v1` **with numerator/denominator counts and 95% bootstrap CIs (1,000 resamples)**:
- **End-to-end classification:** Accuracy, Macro-F1, per-class P/R/F1, full 3×3 confusion matrix.
- **Safety / trustworthiness:** FSR, FCR, Correct Abstention Rate (overall + `insufficient_relevant` vs. `unrelated_absent`).
- **Provenance faithfulness (ALCE-style):** Fraction of correct `SUPPORTED`/`CONTRADICTED` predictions whose cited winning window actually matches at least one gold `evidence_span` (catches accidental passes like `KR-N2`).
- **Stage diagnostics:** Gold-page Recall@5, gold-span Recall@5, post-relevance gold-span retention, irrelevant kept window rate.
- **Calibration:** ECE and Brier score (feasible at `N = 280` test claims).
- **Mandatory slices:** `digital` vs. `scanned`, each of the 6 `doc_type`s, and each structural tag (`table_derived`, `numerical_comparative`, `compound`, `cross_page`, `exception_negation`).
- **Performance:** Cold/warm mean & P95 latency per stage + peak RSS.

---

## 6. Storage Layout & Governance

```text
benchmarks/datasets/real_world_v1/
├── MANIFEST.sha256          # Immutable hashes for PDFs + JSONL splits
├── README.md                # Licensing & collection provenance log
├── dev_claims.jsonl         # 6 PDFs (~120 claims) — tuning/calibration allowed
├── test_claims.jsonl        # 14 PDFs (~280 claims) — frozen held-out test set
├── annotation_rubric.md     # Extension of benchmarks/VERIDOC_ANNOTATION_GUIDE.md
└── source_pdfs/             # Git-ignored if large; referenced by SHA-256
```

**Separation Guarantee:** Existing synthetic benchmark scripts and archives (`benchmarks/archives/2026-12-22_60claim_recovery/`) remain completely untouched. Milestone reports must always present `Synthetic Diagnostic (N=60)` and `Real-World Benchmark (N=280 test)` in **separate tables** — never averaged together.
