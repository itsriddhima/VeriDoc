# VeriDoc | End-to-End Product Evaluation Report

**Evaluation Date:** December 22, 2026  
**System Under Test:** VeriDoc Backend API (`http://127.0.0.1:8000/api/v1/verify`)  
**Policy Profile:** `experimental_m1_6` (default: `min_decisive_probability=0.50`, `min_entailment_probability=0.80`, `min_contradiction_probability=0.75`, `min_conflict_probability=0.60`, `min_supporting_sources=1`)  
**Windowing / NLI / Embeddings:** `window_2` | `cross-encoder/nli-MiniLM2-L6-H768` (ONNX) | `nomic-embed-text` (Ollama) + Qdrant (`top_k=5`, `chunk_size=800`, `chunk_overlap=120`)

> [!IMPORTANT]
> **Evaluation Integrity Statement:** This evaluation is a **60-claim diagnostic benchmark** across three 6-page synthetic PDFs. It is **not** proof of general reliability or production readiness. All code, thresholds, models, schemas, and database records were left untouched.

---

## 1. Document Ingestion Summary

All three attached PDFs were already ingested in `backend/data/veridoc.db` (`documents` table) and indexed in Qdrant (`veridoc_chunks` collection):

| Document | DB `documents.id` (unhyphenated) | Canonical Qdrant `source_id` (hyphenated) | Pages | Status | Retrieval Check (`/retrieve`, `top_k=3`) |
|---|---|---|---:|---|---|
| `Kestrel_Robotics_Employee_Handbook_2026.pdf` | `47b45bd02f904a4a840662268b7bff56` | `47b45bd0-2f90-4a4a-8406-62268b7bff56` | 6 | `completed` | 3 passages returned |
| `VerveMetrics_Annual_Report_FY2025.pdf` | `12238f86cb334498bb8148434393d856` | `12238f86-cb33-4498-bb81-48434393d856` | 6 | `completed` | 3 passages returned |
| `SynBio_Research_Paper_2026.pdf` | `1ca7628c09e741709b90e4b44928fd66` | `1ca7628c-09e7-4170-9b90-e4b44928fd66` | 6 | `completed` | 3 passages returned |

> [!WARNING]
> **Critical API Integration Bug Discovered Before Canonical Run:**  
> `POST /api/v1/documents/{document_id}/retrieve` normalizes `document_id` via `str(UUID(document_id))` before querying Qdrant. In contrast, `POST /api/v1/verify` passes `document_id` verbatim to Qdrant without normalization. When all 60 claims were initially submitted using the exact `documents.id` stored in SQLite (32-char hex without hyphens), **60/60 claims (100.0%) returned `INSUFFICIENT_EVIDENCE` with `reason_code="NO_EVIDENCE"` and `0` retrieved chunks**. To evaluate the downstream pipeline stages, the full 60-claim benchmark was executed using the canonical hyphenated UUIDs.

---

## 2. Individual Document Scorecards (Measured Results)

### 2.1 `Kestrel_Robotics_Employee_Handbook_2026.pdf` ($N = 20$)

| Metric | Value | Numerator / Denominator |
|---|---|---|
| API Success Rate / Execution Failure Rate | 100.0% / 0.0% | 20/20 / 0/20 |
| Accuracy | 30.0% | 6/20 |
| Macro-F1 | 27.2% | Mean of 3 class F1s (25.0%, 16.7%, 40.0%) |
| `SUPPORTED` Precision / Recall / F1 | 100.0% / 14.3% / 25.0% | P: 1/1, R: 1/7 |
| `CONTRADICTED` Precision / Recall / F1 | 20.0% / 14.3% / 16.7% | P: 1/5, R: 1/7 |
| `INSUFFICIENT_EVIDENCE` Precision / Recall / F1 | 28.6% / 66.7% / 40.0% | P: 4/14, R: 4/6 |
| False `SUPPORT` Rate | 0.0% | 0/13 |
| False `CONTRADICTION` Rate | 30.8% | 4/13 |
| Correct Abstention Rate | 66.7% | 4/6 |
| Relevant Page Retrieval Rate | 100.0% | 17/17 (claims with ground-truth page) |
| Evidence Retrieval Failure Rate | 0.0% | 0/17 |
| Irrelevant Windows Reaching NLI | 61.4% | 314/511 (`page != expected_page` or absent) |
| Table / Numerical Claim Accuracy | 0.0% | 0/2 |
| Compound Claim Decomposition Success Rate | 100.0% | 2/2 (`KR-P1`, `KR-P2`) |
| Server Latency (mean / median / p95) | 8,107.4 / 6,993.8 / 13,871.1 ms | $n = 20$ |
| Client Latency (mean / median / p95) | 8,125.4 / 7,016.3 / 13,882.5 ms | $n = 20$ |

### 2.2 `VerveMetrics_Annual_Report_FY2025.pdf` ($N = 20$)

| Metric | Value | Numerator / Denominator |
|---|---|---|
| API Success Rate / Execution Failure Rate | 100.0% / 0.0% | 20/20 / 0/20 |
| Accuracy | 30.0% | 6/20 |
| Macro-F1 | 23.6% | Mean of 3 class F1s (0.0%, 28.6%, 42.1%) |
| `SUPPORTED` Precision / Recall / F1 | 0.0% / 0.0% / 0.0% | P: 0/0, R: 0/7 |
| `CONTRADICTED` Precision / Recall / F1 | 28.6% / 28.6% / 28.6% | P: 2/7, R: 2/7 |
| `INSUFFICIENT_EVIDENCE` Precision / Recall / F1 | 30.8% / 66.7% / 42.1% | P: 4/13, R: 4/6 |
| False `SUPPORT` Rate | 0.0% | 0/13 |
| False `CONTRADICTION` Rate | 38.5% | 5/13 |
| Correct Abstention Rate | 66.7% | 4/6 |
| Relevant Page Retrieval Rate | 100.0% | 17/17 |
| Evidence Retrieval Failure Rate | 0.0% | 0/17 |
| Irrelevant Windows Reaching NLI | 77.3% | 471/609 |
| Table / Numerical Claim Accuracy | 0.0% | 0/2 |
| Compound Claim Decomposition Success Rate | 0.0% | 0/2 (`VM-P1`, `VM-P2`) |
| Server Latency (mean / median / p95) | 8,805.0 / 8,366.0 / 12,842.6 ms | $n = 20$ |
| Client Latency (mean / median / p95) | 8,819.7 / 8,385.0 / 12,863.5 ms | $n = 20$ |

### 2.3 `SynBio_Research_Paper_2026.pdf` ($N = 20$)

| Metric | Value | Numerator / Denominator |
|---|---|---|
| API Success Rate / Execution Failure Rate | 100.0% / 0.0% | 20/20 / 0/20 |
| Accuracy | 25.0% | 5/20 |
| Macro-F1 | 14.5% | Mean of 3 class F1s (0.0%, 43.5%, 0.0%) |
| `SUPPORTED` Precision / Recall / F1 | 0.0% / 0.0% / 0.0% | P: 0/1, R: 0/7 |
| `CONTRADICTED` Precision / Recall / F1 | 31.2% / 71.4% / 43.5% | P: 5/16, R: 5/7 |
| `INSUFFICIENT_EVIDENCE` Precision / Recall / F1 | 0.0% / 0.0% / 0.0% | P: 0/3, R: 0/6 |
| False `SUPPORT` Rate | 7.7% | 1/13 (`SB-C4`) |
| False `CONTRADICTION` Rate | 84.6% | 11/13 |
| Correct Abstention Rate | 0.0% | 0/6 |
| Relevant Page Retrieval Rate | 100.0% | 17/17 |
| Evidence Retrieval Failure Rate | 0.0% | 0/17 |
| Irrelevant Windows Reaching NLI | 75.0% | 429/572 |
| Table / Numerical Claim Accuracy | 50.0% | 1/2 (`SB-N2` passed via unrelated text) |
| Compound Claim Decomposition Success Rate | 0.0% | 0/2 (`SB-P1`, `SB-P2`) |
| Server Latency (mean / median / p95) | 8,183.7 / 6,964.6 / 16,671.8 ms | $n = 20$ |
| Client Latency (mean / median / p95) | 8,203.3 / 6,990.2 / 16,680.7 ms | $n = 20$ |

---

## 3. Consolidated Scorecard & Confusion Matrix ($N = 60$)

### 3.1 Consolidated Confusion Matrix (Rows = Expected, Columns = Actual)

| Expected \ Actual | `SUPPORTED` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | Total |
|---|---:|---:|---:|---:|
| **`SUPPORTED`** | **1** | 10 | 10 | **21** |
| **`CONTRADICTED`** | 1 | **8** | 12 | **21** |
| **`INSUFFICIENT_EVIDENCE`** | 0 | 10 | **8** | **18** |
| **Total** | **2** | **28** | **30** | **60** |

### 3.2 Consolidated Metrics

| Category | Metric | Value | Numerator / Denominator |
|---|---|---|---|
| **Verdict Quality** | Accuracy | **28.3%** | 17 / 60 |
| | Macro-F1 | **24.9%** | (8.7% + 32.7% + 33.3%) / 3 |
| | `SUPPORTED` Precision / Recall / F1 | 50.0% / 4.8% / 8.7% | P: 1/2, R: 1/21 |
| | `CONTRADICTED` Precision / Recall / F1 | 28.6% / 38.1% / 32.7% | P: 8/28, R: 8/21 |
| | `INSUFFICIENT_EVIDENCE` Precision / Recall / F1 | 26.7% / 44.4% / 33.3% | P: 8/30, R: 8/18 |
| | False `SUPPORT` Rate | **2.6%** | 1 / 39 |
| | False `CONTRADICTION` Rate | **51.3%** | 20 / 39 |
| | Correct Abstention Rate | **44.4%** | 8 / 18 |
| **Retrieval & Evidence** | Relevant Page Retrieval Rate | **100.0%** | 51 / 51 (claims with ground-truth page) |
| | Evidence Retrieval Failure Rate | **0.0%** | 0 / 51 |
| | Irrelevant Evidence Reaching NLI | **71.7%** | 1,214 / 1,692 windows |
| | Relevant Evidence Incorrectly Rejected | **N/A** | Relevance filtering is not implemented |
| | Table / Numerical Claim Accuracy | **16.7%** | 1 / 6 |
| | Compound Claim Decomposition Success Rate | **33.3%** | 2 / 6 |
| **Performance & Reliability** | API Success Rate | **100.0%** | 60 / 60 (with canonical UUIDs) |
| | Execution Failure Rate | **0.0%** | 0 / 60 |
| | Server Latency (mean / median / p95) | **8,365.4 / 7,432.6 / 14,209.4 ms** | $n = 60$ |
| | Client Latency (mean / median / p95) | **8,382.8 / 7,461.1 / 14,228.1 ms** | $n = 60$ |

---

## 4. Claim-Level Failure Table (43 Failures)

Primary failure stages: **(1)** PDF extraction, **(2)** Chunking, **(3)** Retrieval, **(4)** Evidence windowing, **(5)** Relevance filtering (absent), **(6)** NLI classification, **(7)** Evidence aggregation, **(8)** Claim decomposition (incl. sentence splitting), **(9)** API / execution.

| ID | Expected | Actual | Pg | Primary Stage | Retrieved Passage / Signal | Failure Reason |
|---|---|---|---:|---|---|---|
| `KR-S1` | `SUPPORTED` | `CONTRADICTED` | 1 | 8. Claim decomposition | `S0`: `'Kestrel Robotics, Inc.'` vs pg 5 `'Airfare Class'` (`C=0.990`) | `split_sentences` split on `Inc.` and `Dr.` into 3 fragments; NLI contradicted fragments against unrelated pages. |
| `KR-S2` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 2 | 7. Evidence aggregation | Pg 2 meal/rest break (`E=0.971` -> `SUPPORTED`) | `_POTENTIAL_COMPOUND_CUE` matched `"and"` in noun phrase; `decomposition_limitation` overrode `SUPPORTED` to `INSUFFICIENT_EVIDENCE`. |
| `KR-S3` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 4 | 4. Evidence windowing | Pg 4 `'Primary caregivers receive 16 weeks...'` (`E=0.026, N=0.954`); PTO table (`C=0.510`) | `window_2` dropped the preceding eligibility sentence (`Full-Time Regular... 12 months`), leaving NLI neutral. |
| `KR-S4` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 5 | 4. Evidence windowing | Pg 5 `'Visitors must be escorted... Any safety incident...'` (`E=0.002, N=0.994`) | `window_2` omitted the preceding sentence naming Austin Lab / Portland Prototyping Bay. |
| `KR-C1` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 2 | 6. NLI classification | Pg 2 Footnote 1 retrieved; max `C=0.525` on pg 3 401(k) | NLI failed to detect `EXCEPT Fixed-Term Contractors who are ineligible` as contradicting the claim (`WEAK_CONTRADICTION_ONLY`). |
| `KR-C2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 2 | 6. NLI classification | Pg 2 Section 2.2 retrieved (`E=0.004, C=0.259, N=0.97+`) | NLI scored `NEUTRAL_ONLY` on exception clause (`Hardware Assembly Technicians... are exempt`). |
| `KR-C3` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 3 | 6. NLI classification | Pg 3 Section 3.2 retrieved; max `C=0.584` on pg 3 401(k) | NLI failed to contradict `0% individual multiplier` against `partial individual bonus multiplier`. |
| `KR-C4` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 4 | 6. NLI classification | Pg 4 `'Employees may not cash out unused sabbatical weeks...'` (`C=0.693`) | NLI contradiction (`0.693`) fell below uncalibrated `0.75` threshold (`WEAK_CONTRADICTION_ONLY`). |
| `KR-I2` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | 6 | 5. Relevance filtering | Pg 1 header `'KESTREL ROBOTICS, INC. Employee Handbook...'` (`C=0.805`) | Unfiltered page 1 header reached NLI and triggered false contradiction (`C=0.805 >= 0.75`). |
| `KR-U1` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | — | 5. Relevance filtering | Pg 1 `'This handbook outlines the policies...'` (`C=0.930`) | Absent SSH-key claim fed against unrelated pg 1 overview; NLI hallucinated `C=0.930`. |
| `KR-N1` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 3 | 6. NLI classification | Pg 3 Table 3.1 + Footnote 2 (`E=0.004`, `C=0.601` on D1 row) | NLI cannot multiply `$116,000 * 0.95 = $110,200` across table and footnote. |
| `KR-N2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 1 | 6. NLI classification | Pg 1 `'642 active personnel... 418 at Portland'` (`E=0.025, C=0.072`) | NLI cannot compute `418 / 642 = 65.11% < 70%`. |
| `KR-P1` | `SUPPORTED` | `CONTRADICTED` | 3 | 5. Relevance filtering | `S0.A0` `SUPPORTED` (`E=0.973`); `S0.A1` `'their own salary deferrals...'` vs pg 4 PTO forfeiture (`C=0.918`) | Unrelated pg 4 PTO carryover chunk reached NLI for `S0.A1` and triggered false contradiction. |
| `KR-P2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 4 | 6. NLI classification | `S0.A0` (`E=0.002`), `S0.A1` (`E=0.005, C=0.026`) | NLI scored `NEUTRAL_ONLY` on both decomposed clauses; table row `3 to 5 years 160` not matched to `fourth year`. |
| `VM-S1` | `SUPPORTED` | `CONTRADICTED` | 1 | 8. Claim decomposition | `S0`: `'VerveMetrics Holdings Corp.'` (`E=0.989`); `S1` vs pg 4 repurchase (`C=0.989`) | `split_sentences` split on `Corp.`, then unrelated pg 4 chunk contradicted `S1`. |
| `VM-S2` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 2 | 6. NLI classification | Pg 2 Gross Margin Commentary (`E=0.091, C=0.450`) | NLI failed to entail verbatim gross margin improvement (`NEUTRAL_ONLY`). |
| `VM-S3` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 6 | 5. Relevance filtering | Pg 6 (`E=0.988`) vs Pg 3 `'1,840 total enterprise customers'` (`C=0.966`) | Unrelated pg 3 customer count caused false conflict with pg 6 (`CONFLICTING_EVIDENCE`). |
| `VM-S4` | `SUPPORTED` | `CONTRADICTED` | 4 | 5. Relevance filtering | Pg 5 `'Note 4: Acquisition of TraceLogic GmbH...'` (`C=0.992`) | Unrelated pg 5 acquisition note caused `C=0.992` on share repurchase claim. |
| `VM-S5` | `SUPPORTED` | `CONTRADICTED` | 6 | 5. Relevance filtering | Pg 5 header `'VERVEMETRICS HOLDINGS CORP. Annual Report...'` (`C=0.775`) | Unrelated pg 5 header caused `C=0.775` on verbatim auditor claim. |
| `VM-C1` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 2 | 1. PDF extraction | Pg 2 table flattened (`64.4 65.6 61.1`); `E=0.065, C=0.044` | Flattened table loses column-year alignment (`FY2025` vs `FY2024`); NLI scored `NEUTRAL_ONLY`. |
| `VM-C3` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 6 | 6. NLI classification | Pg 6 `'assumes no additional acquisitions...'` (`E=0.135, C=0.032`) | NLI failed to detect `no additional acquisitions` contradicting `at least one additional software acquisition`. |
| `VM-C5` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 4 | 1. PDF extraction | Pg 4 table (`E=0.581`) vs Pg 1 table (`C=0.503`) | Flattened balance sheet table lacked column-header binding, causing `CONFLICTING_EVIDENCE` instead of `CONTRADICTED`. |
| `VM-I1` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | 1 | 8. Claim decomposition | `S0`: `'Julian Mercer became... Corp.'` (`E=0.969, C=0.994`); `S1`: `'in 2021.'` (`C=0.990`) | `split_sentences` split on `Corp.`, creating fragment `'in 2021.'` contradicted by pg 6 header. |
| `VM-U2` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | — | 5. Relevance filtering | Pg 3 `'APAC 55.4 48.5 11.5% +14.2%'` (`C=0.900`) | Absent TPU claim contradicted by unrelated APAC revenue table row. |
| `VM-N1` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 2 | 6. NLI classification | Pg 5 Non-GAAP table (`C=0.534`); Pg 2 table (`E=0.042`) | NLI cannot sum `112.6 + 134.2 + 48.6 = 295.4` across table rows. |
| `VM-N2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 4 | 6. NLI classification | Pg 4 Balance Sheet (`E=0.237, C=0.317`) | NLI cannot compute `156.8 / 568.4 = 27.59% != 18.0%`. |
| `VM-P1` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 4 | 8. Claim decomposition | Pg 4 FCF (`E=0.228`); Pg 5 Goodwill (`C=0.587`) | Failed to decompose; `decomposition_limitation` + `WEAK_CONTRADICTION_ONLY` blocked support. |
| `VM-P2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 1 | 8. Claim decomposition | Pg 3 customers (`C=0.644`) | Failed to decompose; NLI contradiction (`0.644`) below `0.75` threshold. |
| `SB-S1` | `SUPPORTED` | `CONTRADICTED` | 1 | 5. Relevance filtering | Pg 1 (`E=0.775`) vs Pg 3 HPLC `'89.2% TPA and 2.2% MHET'` (`C=0.903`) | Unrelated pg 3 HPLC window caused `C=0.903`, overriding non-decisive pg 1 `E=0.775 < 0.80`. |
| `SB-S2` | `SUPPORTED` | `CONTRADICTED` | 2 | 8. Claim decomposition | `S0`: `'...expressed in E.'` (`C=0.781`); `S1`: `'coli BL21(DE3)...'` (`C=0.933`) | `split_sentences` split on `E.` in `E. coli`; both fragments contradicted by unrelated pages. |
| `SB-S3` | `SUPPORTED` | `CONTRADICTED` | 3 | 5. Relevance filtering | Pg 3 Sec 3.2 (`E=0.426`) vs Pg 3 Table 1 footnote `p = 0.004` (`C=0.809`) | Unrelated t-test footnote contradicted Sec 3.2 claim (`C=0.809`). |
| `SB-S4` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 4 | 5. Relevance filtering | Pg 4 Sec 4.2 (`E=0.985`) vs Pg 4 `'CascPET-4M retained only 38%...'` (`C=0.831`) | Next sentence on `CascPET-4M` triggered `C=0.831`, creating `CONFLICTING_EVIDENCE`. |
| `SB-S5` | `SUPPORTED` | `INSUFFICIENT_EVIDENCE` | 5 | 5. Relevance filtering | Pg 5 Sec 5 (`E=0.987`) vs Pg 1 `'MSP $1.18/kg'` (`C=0.778`) | Unrelated pg 1 abstract sentence triggered `C=0.778`, creating `CONFLICTING_EVIDENCE`. |
| `SB-C2` | `CONTRADICTED` | `INSUFFICIENT_EVIDENCE` | 4 | 6. NLI classification | Pg 4 Sec 4.2 (`E=0.295, C=0.293`) | NLI failed to invert comparison (`81%` vs `38%`) for `higher catalytic activity`. |
| `SB-C4` | `CONTRADICTED` | `SUPPORTED` | 5 | 6. NLI classification | Pg 5 `'$1.18/kg, compared to $1.04/kg...'` (`E=0.845, C=0.040`) | **False SUPPORT:** NLI matched `$1.18/kg` and `$1.04/kg` without checking `1.18 < 1.04` is false. |
| `SB-I1` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | 4 | 5. Relevance filtering | Pg 6 `'Funding: This work was supported...'` (`C=0.808`) | Unrelated pg 6 funding acknowledgment caused `C=0.808`. |
| `SB-I2` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | 1 | 8. Claim decomposition | `S0`: `'Dr.'`, `S1`: `'Anika Rao... Prof.'`, `S2`: `'Kenji Takahashi...'` (`C=0.826–0.996`) | `split_sentences` split on `Dr.` and `Prof.`; fragments contradicted by references/Sec 3.2. |
| `SB-I3` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | 1 | 6. NLI classification | Pg 1 `'exceeded 82 million metric tons in 2024'` (`C=0.817`) | NLI falsely treated `> 82M` as contradicting `85.4M` (`C=0.817`). |
| `SB-U1` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | — | 5. Relevance filtering | Pg 2 `'JOURNAL OF APPLIED BIOCATALYSIS (FICTIONAL) Vol.'` (`C=0.856`) | Absent PDB claim contradicted by unrelated page header. |
| `SB-U2` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | — | 5. Relevance filtering | Pg 6 `'Funding: This work was supported...'` (`C=0.813`) | Absent manufacturer claim contradicted by unrelated funding text. |
| `SB-U3` | `INSUFFICIENT_EVIDENCE` | `CONTRADICTED` | — | 5. Relevance filtering | Pg 2 `'C203/C239 disulfide bridge)... >95% purity'` (`C=0.782`) | Absent GenBank claim contradicted by unrelated purification text. |
| `SB-N1` | `SUPPORTED` | `CONTRADICTED` | 4 | 5. Relevance filtering | Pg 3 Sec 3.2 (`C=0.876`); Pg 4 Table 2 (`E=0.341`) | Unrelated pg 3 HPLC text caused `C=0.876`; NLI also failed `25.80 / 6.81 > 3.5`. |
| `SB-P1` | `SUPPORTED` | `CONTRADICTED` | 6 | 5. Relevance filtering | Pg 3 Sec 3.2 (`C=0.930`) | Unrelated pg 3 HPLC text caused `C=0.930` on `C203/C239` + `70.4°C` claim. |

> [!NOTE]
> **Lucky / Accidental Passes:** Two of the 17 passing claims (`SB-N2` and `SB-P2`) returned `CONTRADICTED` due to `C=0.860` and `C=0.916` on the unrelated Page 3 Section 3.2 HPLC passage rather than Page 3 Table 1.

---

## 5. Five Highest-Priority Engineering Weaknesses

1. **Missing Relevance / Premise-Filtering Gate Before NLI (Causes 51.3% False Contradiction Rate):**  
   `71.7%` (1,214/1,692) of `window_2` windows sent to NLI are from non-matching pages or unrelated sections. `nli-MiniLM2-L6-H768` systematically assigns `0.75–0.99` contradiction probability to unrelated text (headers, footers, funding, unrelated tables), causing 17/43 failures and 20/39 false contradictions.
2. **Broken Sentence Splitting on Abbreviations (`split_sentences`):**  
   `split_sentences` splits on `Inc.`, `Corp.`, `Dr.`, `Prof.`, and `E.` (`E. coli`), corrupting 5/60 claims (8.3%) into meaningless fragments before retrieval/NLI.
3. **Unnormalized `document_id` UUID in `/api/v1/verify`:**  
   `/api/v1/verify` does not canonicalize `document_id` via `str(UUID(document_id))`, causing 100% `NO_EVIDENCE` retrieval failure when callers pass the 32-char hex IDs stored in `veridoc.db`.
4. **Overly Conservative Compound-Cue Blocking & Weak Decomposition:**  
   `_POTENTIAL_COMPOUND_CUE` flags benign noun-phrase conjunctions (`"and"` in `KR-S2`) and forces `SUPPORTED` → `INSUFFICIENT_EVIDENCE`, while failing to decompose 4/6 actual compound claims (`VM-P1`, `VM-P2`, `SB-P1`, `SB-P2`).
5. **Lack of Table Structure Preservation & Numerical Reasoning:**  
   `pypdf` flattens tables without row/header bindings (`VM-C1`, `VM-C5`), and MiniLM NLI cannot perform arithmetic or inequality checks—producing the benchmark's only False `SUPPORT` (`SB-C4`: `$1.18/kg < $1.04/kg` scored `E=0.845`) and 1/6 numerical/table accuracy.

---

## 6. Recommended Next Engineering Milestone

**Milestone M2.1 — Pre-NLI Relevance Filtering, Abbreviation-Safe Sentence Splitting, and Canonical ID Normalization:**
1. **Normalize `document_id`** in `VerificationPipelineService` / `QdrantVectorStore.search` using `str(UUID(document_id))` (matching `/retrieve`) and add an integration test.
2. **Add a Pre-NLI Relevance Gate** (e.g., cross-encoder reranker / lexical+semantic relevance threshold) so topically unrelated `window_2` windows (especially headers/footers and non-matching entities) are filtered out before NLI, preventing false contradictions on absent/unrelated claims.
3. **Fix `split_sentences`** to handle standard abbreviations (`Inc.`, `Corp.`, `Dr.`, `Prof.`, `et al.`, taxonomic initials like `E. coli`) and decimal/version numbers.
4. **Refine Compound Decomposition Gate** so `_POTENTIAL_COMPOUND_CUE` only triggers when multiple finite clauses exist, rather than blocking noun-phrase conjunctions (`KR-S2`).
5. **Defer Table/Arithmetic Claims** to a dedicated structured-table extractor + deterministic numerical/comparison verifier in M2.2, and re-run this frozen 60-claim benchmark as a regression suite.
