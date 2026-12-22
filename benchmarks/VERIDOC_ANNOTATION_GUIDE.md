# VeriDoc M1.3: Human-Verified Claim–Evidence Annotation Guide & Schema

This specification defines the annotation schema, labelling rules, positive and negative category examples, human-review governance workflow, and validation gates for building VeriDoc's `veridoc_domain` (and `supplementary_diagnostic`) NLI evaluation datasets.

> **Core Epistemic Rule:** Annotators judge **textual consistency between the supplied `premise` (retrieved evidence chunk) and `hypothesis` (atomic claim)**—never external real-world knowledge, never retrieval topicality, and never final VeriDoc product verdicts (`SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`).

---

## 1. Reconciling Repository Specification Conflicts (Phase A Audit Record)

Before annotating or compiling datasets, note two specification discrepancies identified in the repository:

1. **Per-split pilot warning threshold vs. calibration target count:**
   - `benchmarks/M1_3_EVALUATION_AND_DATASETS.md` (lines 68–70) states: *"To exceed the 200-example pilot threshold (`PILOT_SAMPLE_WARNING_THRESHOLD = 200` per evaluated split), target `>= 360` human-verified pairs across `>= 60` independent public-domain / permissive documents and web pages: `calibration` split (~40%, `>= 140` pairs, `>= 24` distinct `source_id`s); `held_out_test` split (~60%, `>= 220` pairs, `>= 36` distinct `source_id`s)."*
   - `benchmarks/scripts/nli_eval_metrics.py` (lines 44 and 357) evaluates `is_pilot_sample = len(validated_examples) < 200` **independently per split file**. Consequently, a 140-pair `calibration` split (`140 < 200`) still triggers `is_pilot_sample: true` in the harness output.
   - **Operational rule:** Do not silently alter `PILOT_SAMPLE_WARNING_THRESHOLD = 200`. Treat `>= 140` calibration / `>= 220` held-out (`>= 360` total) as the minimum documented M1.3 target from `M1_3_EVALUATION_AND_DATASETS.md`, and `>= 200` calibration / `>= 220` held-out (`>= 420` total) if clearing the `is_pilot_sample` flag on **both** split files is required.

2. **Legacy 4-column CSV vs. 9-field M1.3 schema vs. `gold_label` annotation field:**
   - Untracked legacy `benchmarks/datasets/README.md` (lines 11–13) lists a 4-column CSV (`example_id,premise,hypothesis,label`) lacking `track`, `split`, `source_id`, `category`, and `provenance`. That legacy format is incompatible with the committed M1.3 ONNX evaluation harness.
   - Committed `benchmarks/scripts/nli_eval_metrics.py` (`parse_example_record`, lines 145–191) requires 9 fields using field name `label`.
   - The M1.3 human-annotation workflow uses `gold_label` alongside explicit human-review metadata (`review_status`, `reviewer_id`, `reviewed_at_utc`, etc.) during curation, and deterministically compiles **only `approved` human-reviewed records** into the frozen 9-field M1.3 evaluation JSONL (`gold_label` mapped to `label`) via `benchmarks/scripts/m1_3_dataset_validation.py`.

---

## 2. Annotation Worksheet Schema & Compiled Evaluation Schema

### A. Human-Annotation Worksheet Schema (`.annotations.jsonl`)

Each line in an annotation worksheet is a UTF-8 JSON object with the following fields:

| Field | Type / Allowed Values | Requirement |
|---|---|---|
| `example_id` | Non-empty string (no leading/trailing whitespace) | Globally unique across all splits and batches (e.g., `vd_cal_0001`) |
| `track` | `"veridoc_domain"` \| `"supplementary_diagnostic"` | Homogeneous within a dataset batch |
| `split` | `"calibration"` \| `"held_out_test"` | Assigned at the **`source_id`** level prior to hypothesis authoring |
| `source_id` | Non-empty string | Stable identifier of the source PDF/web document (e.g., `nist_ai_rmf_p12`) |
| `category` | One of the 7 target categories (for `veridoc_domain`) | Phenomenon slice tag (Section 4) |
| `premise` | Non-empty string (verbatim whitespace preserved) | Exact retrieved evidence chunk (~300–800 chars; no NUL/control bytes) |
| `hypothesis` | Non-empty string (verbatim whitespace preserved) | Single atomic factual claim (~1 sentence; self-contained) |
| `gold_label` | `"entailment"` \| `"contradiction"` \| `"neutral"` \| `null` | `null` allowed **only** while `review_status != "approved"` |
| `review_status` | `"pending_human_review"` \| `"approved"` \| `"needs_revision"` \| `"rejected"` | Only `"approved"` rows may enter evaluation datasets |
| `candidate_origin` | Non-empty string | Origin tag (e.g., `"human_authored"`, `"ai_assisted_candidate"`, `"ragtruth_qa_candidate"`) |
| `source_license` | Non-empty string | Verified license of source text (e.g., `"US-Public-Domain"`, `"CC-BY-4.0"`, `"Apache-2.0"`) |
| `source_locator` | Non-empty string | Traceable page/section/URL locator within the source |
| `reviewer_id` | String or `null` | Required non-empty **human** reviewer handle when `review_status == "approved"` (automated/AI handles are rejected) |
| `reviewed_at_utc` | ISO-8601 UTC timestamp string or `null` | Required UTC timestamp (e.g., `"2026-12-20T18:30:00Z"`) when `review_status == "approved"` |
| `review_notes` | String (may be empty `""`) | Optional rationale or rejection reason |

### B. Compiled M1.3 Evaluation Schema (`.jsonl`)

When `m1_3_dataset_validation.py compile` runs on a human-reviewed annotation file:
- Any `pending_human_review` or `needs_revision` record causes compilation to **fail explicitly** under `--require-complete` so incomplete batches are never mistaken for finished benchmarks.
- `rejected` records are excluded and counted in the compilation audit summary.
- `approved` records are emitted in deterministic `example_id` order as the exact 9-field M1.3 evaluation schema consumed by `evaluate_onnx_nli.py`:
  `example_id`, `track`, `split`, `source_id`, `category`, `premise`, `hypothesis`, `label` (`= gold_label`), and `provenance` (`= human_verified:<reviewer_id>:<dataset_version>`).

---

## 3. Core Labelling Principles

1. **Premise = Evidence, Hypothesis = Atomic Claim:**
   - Ask: *"Assuming the `premise` passage is true within its stated scope, must the `hypothesis` be true (`entailment`), must the `hypothesis` be false (`contradiction`), or could the `hypothesis` be either true or false without additional facts (`neutral`)?"*
2. **Ignore External World Knowledge:**
   - If a passage states *"Project Helios launched in 2021"* (even if an external website claims 2022) and the hypothesis says *"Project Helios launched in 2021"*, the NLI label is **`entailment`**.
   - Conversely, if the passage only states *"Project Helios was developed in Zurich"* and the hypothesis says *"Switzerland hosted Project Helios's development"*, standard lexical/geographic entailment is avoided unless clear from text; prefer self-contained claims that do not depend on unstated background encyclopedic facts.
3. **Self-Contained Atomic Claims Only:**
   - Reject or revise hypotheses with dangling pronouns (*"It reduced latency by 18%"*, *"This policy applies to contractors"*) where the referent is missing from the hypothesis.
   - Split compound claims (*"Revenue grew 12% and headcount fell 4%"*) into separate atomic examples.
4. **Verbatim Preservation & 512-Token Budget:**
   - Never strip internal formatting or line breaks from `premise` chunks; VeriDoc's `CrossEncoderNLIProvider` tokenizes raw chunk text without silent truncation and rejects pairs exceeding **512 combined tokens** (`NLIInputError`).

---

## 4. Target Categories: Definitions, Positive Examples, and Negative Traps

For `track="veridoc_domain"`, every example must use one of these **7 exact category tags** and respect its permitted label set:

### 1. `direct_support` — Permitted `gold_label`: `entailment`
The hypothesis states a single factual proposition explicitly present in the premise with minimal lexical transformation.

- **Positive example (`entailment`):**
  - *Premise:* `"Section 4.2: Backup snapshots are retained in cold object storage for 90 calendar days before automated lifecycle deletion."`
  - *Hypothesis:* `"Backup snapshots are kept in cold object storage for 90 calendar days prior to automated deletion."`
- **Negative / Trap counterexample (DO NOT label `direct_support` / `entailment`):**
  - *Premise:* `"Section 4.2: Backup snapshots are retained in cold object storage for 90 calendar days before automated lifecycle deletion."`
  - *Hypothesis:* `"Backup snapshots are retained for 90 calendar days to satisfy SOC 2 compliance rules."`
  - *Why invalid here:* SOC 2 compliance is unstated in the premise. Label **`neutral`** under `high_overlap_neutral` or `extrinsic_hallucination`.

### 2. `paraphrase_support` — Permitted `gold_label`: `entailment`
The hypothesis expresses the exact same fact as the premise through syntactic restructuring, active/passive voice conversion, or unambiguous synonymy without adding or strengthening claims.

- **Positive example (`entailment`):**
  - *Premise:* `"Because the secondary valve failed to seal during pressure testing, engineers halted the propellant transfer."`
  - *Hypothesis:* `"Propellant transfer was stopped by engineers after a seal failure in the secondary valve during pressure testing."`
- **Negative / Trap counterexample (DO NOT label `paraphrase_support` / `entailment`):**
  - *Premise:* `"Preliminary benchmarks suggest the quantized encoder reduces CPU latency on short passages."`
  - *Hypothesis:* `"The quantized encoder guarantees lower CPU latency across workloads."`
  - *Why invalid here:* *"suggest ... on short passages"* was strengthened to *"guarantees ... across workloads"*. Label **`neutral`** under `quantifier_hedge_shift`.

### 3. `numeric_date_mismatch` — Permitted `gold_label`: `contradiction`
The hypothesis refers to the exact same entity, metric, scope, and event as the premise, but alters a number, date, percentage, duration, unit, or inequality so both cannot simultaneously hold.

- **Positive example (`contradiction`):**
  - *Premise:* `"In FY2024, the municipal water plant treated 18.4 million gallons per day across its two filtration basins."`
  - *Hypothesis:* `"The municipal water plant treated 28.4 million gallons per day in FY2024."`
- **Negative / Trap counterexample (DO NOT label `contradiction`):**
  - *Premise:* `"In FY2024, the municipal water plant treated 18.4 million gallons per day across its two filtration basins."`
  - *Hypothesis:* `"In FY2025, the municipal water plant treated 21.0 million gallons per day."`
  - *Why invalid here:* FY2025 volume is completely unmentioned in the FY2024 premise; both statements can be true simultaneously. Label **`neutral`** under `high_overlap_neutral`.

### 4. `entity_negation_mismatch` — Permitted `gold_label`: `contradiction`
The hypothesis negates an explicit statement, flips polarity/antonyms (*enabled* vs. *disabled*, *approved* vs. *rejected*), or swaps mutually exclusive actors, locations, or roles established in the premise.

- **Positive example (`contradiction`):**
  - *Premise:* `"Inbound SSH access from the public internet is disabled on all production bastion hosts."`
  - *Hypothesis:* `"Production bastion hosts permit inbound SSH connections from the public internet."`
- **Negative / Trap counterexample (DO NOT label `contradiction`):**
  - *Premise:* `"Dr. Alvarez chaired the pharmacology safety subcommittee during the Phase II trial."`
  - *Hypothesis:* `"Dr. Patel chaired the biostatistics review board during the Phase II trial."`
  - *Why invalid here:* Chairing a *different* board does not conflict with Dr. Alvarez chairing the pharmacology safety subcommittee. Label **`neutral`** under `high_overlap_neutral`.

### 5. `high_overlap_neutral` — Permitted `gold_label`: `neutral`
The hypothesis shares heavy lexical/entity overlap with the premise (the primary retrieval false-positive trap for VeriDoc), yet asserts a specific relationship, cause, condition, or comparison that the premise neither entails nor contradicts.

- **Positive example (`neutral`):**
  - *Premise:* `"The 2023 regional rail modernization replaced copper signaling cables along the 42-kilometer northern corridor with redundant fiber-optic links."`
  - *Hypothesis:* `"Replacing copper signaling cables with fiber-optic links on the 42-kilometer northern corridor cut train delays in 2023."`
- **Negative / Trap counterexample (DO NOT label `neutral`):**
  - *Premise:* `"Only hardware security tokens are accepted for administrator authentication."`
  - *Hypothesis:* `"Administrators may authenticate using SMS one-time passcodes."`
  - *Why invalid here:* The explicit exclusivity word *"Only"* directly rules out SMS passcodes. Label **`contradiction`** under `entity_negation_mismatch`.

### 6. `extrinsic_hallucination` — Permitted `gold_label`: `neutral`
The hypothesis introduces a plausible external fact, citation, metric, or mechanism about the topic/entity that has low-to-moderate overlap with the chunk and is entirely absent from the premise without contradicting anything stated.

- **Positive example (`neutral`):**
  - *Premise:* `"Lithium-iron-phosphate cells in the stationary grid pack operate at a nominal cell voltage of 3.2 volts."`
  - *Hypothesis:* `"The stationary grid pack uses liquid glycol cold-plate cooling manufactured in Dresden."`
- **Negative / Trap counterexample (DO NOT label `extrinsic_hallucination` / `neutral`):**
  - *Premise:* `"The stationary grid pack relies exclusively on passive air convection and contains no liquid coolant loops."`
  - *Hypothesis:* `"The stationary grid pack uses liquid glycol cold-plate cooling."`
  - *Why invalid here:* Directly contradicts *"contains no liquid coolant loops"*. Label **`contradiction`** under `entity_negation_mismatch`.

### 7. `quantifier_hedge_shift` — Permitted `gold_label`: `neutral` or `contradiction`
The hypothesis alters epistemic modality (*may*, *can*, *suggests* $\rightarrow$ *must*, *always*, *proves*) or quantifier scope (*some*, *several*, *most* $\rightarrow$ *all*, *none*).
- Use **`neutral`** when strengthening a weaker premise (*"Some regions saw growth"* $\rightarrow$ *"All regions saw growth"* — universal truth is undetermined, not logically impossible).
- Use **`contradiction`** when the quantifier shift is logically incompatible with the premise (*"None of the audited samples contained lead"* $\rightarrow$ *"Some audited samples contained lead"*, or *"At least four sensors failed"* $\rightarrow$ *"No sensors failed"*).

- **Positive example A (`neutral`):**
  - *Premise:* `"In the observational cohort, several participants reported mild headache within 24 hours of dosing."`
  - *Hypothesis:* `"Every participant in the observational cohort experienced a headache within 24 hours of dosing."`
- **Positive example B (`contradiction`):**
  - *Premise:* `"Zero unencrypted endpoints remained active after the October migration."`
  - *Hypothesis:* `"A few unencrypted endpoints remained active after the October migration."`
- **Negative / Trap counterexample (DO NOT label `neutral` or `contradiction`):**
  - *Premise:* `"All twelve regional storage nodes completed checksum verification."`
  - *Hypothesis:* `"At least ten regional storage nodes completed checksum verification."`
  - *Why invalid here:* Twelve logically entails at least ten. Label **`entailment`** under `paraphrase_support`.

---

## 5. Step-by-Step Human-Review Workflow

1. **Assign `source_id` to a Split First (Zero Source Leakage):**
   - Partition source documents/URLs into `calibration` (~40% of sources) and `held_out_test` (~60% of sources) **before** extracting chunks or authoring claims. A `source_id` assigned to `calibration` must never appear in `held_out_test`.
2. **Stage Candidate Worksheet (`pending_human_review`):**
   - Extract verbatim passages (~300–800 chars) from permissively licensed or public-domain documents.
   - Author or AI-draft atomic candidate claims across the 7 categories with `review_status: "pending_human_review"` and `candidate_origin` recorded honestly (`"human_authored"` or `"ai_assisted_candidate"`).
3. **Human Verification & Sign-Off:**
   - A human reviewer inspects each `(premise, hypothesis)` pair against Sections 3–4 without consulting NLI model outputs (preventing model-in-the-loop confirmation bias on VeriDoc domain data).
   - For valid pairs: set `gold_label`, `category`, `review_status: "approved"`, `reviewer_id: "<human_handle>"`, and `reviewed_at_utc: "<ISO-8601-UTC>"`.
   - For ambiguous or compound pairs: either rewrite cleanly before approving or set `review_status: "rejected"` / `"needs_revision"` with `review_notes`.
4. **Automated Validation & Compilation Gate:**
   ```powershell
   backend\.venv\Scripts\python.exe benchmarks\scripts\m1_3_dataset_validation.py validate-annotations `
     --input benchmarks\datasets\veridoc_domain\annotations_v1.jsonl `
     --require-complete
   ```
   ```powershell
   backend\.venv\Scripts\python.exe benchmarks\scripts\m1_3_dataset_validation.py compile-annotations `
     --input benchmarks\datasets\veridoc_domain\annotations_v1.jsonl `
     --dataset-version v1 `
     --calibration-out benchmarks\datasets\veridoc_domain\veridoc_calibration.jsonl `
     --held-out-out benchmarks\datasets\veridoc_domain\veridoc_held_out_test.jsonl `
     --require-complete
   ```
5. **Manifest & Checksum Verification:**
   ```powershell
   backend\.venv\Scripts\python.exe benchmarks\scripts\m1_3_dataset_validation.py validate-manifest `
     --manifest benchmarks\datasets\dataset_manifest.json
   ```
6. **Single-Shot ONNX Evaluation:**
   - Run `benchmarks/scripts/evaluate_onnx_nli.py` only after `validate-manifest` passes. Never tune thresholds or filter examples using `held_out_test` predictions.
