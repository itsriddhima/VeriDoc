# VeriDoc M1.3: NLI Evaluation Harness, Dataset Research & Provenance Specification

This document defines the isolated M1.3 evaluation protocol for comparing pinned ONNX Runtime CPU NLI candidates (`cross-encoder/nli-MiniLM2-L6-H768` and `cross-encoder/nli-deberta-v3-small`) through the frozen M1.2 `CrossEncoderNLIProvider`.

> **Boundary rule:** NLI scores measure premise/hypothesis textual consistency, **not** objective factual truth and **not** final VeriDoc verdicts (`SUPPORTED`, `CONTRADICTED`, `INSUFFICIENT_EVIDENCE`). No production model or verdict threshold is selected by the M1.3 harness alone.

---

## 1. Strictly Separated Evaluation Tracks

`benchmarks/scripts/nli_eval_metrics.py` enforces that every dataset belongs to **exactly one** track and rejects files mixing tracks:

1. **`veridoc_domain` (Primary decision track):** Human-verified pairs built from VeriDoc-style 800-character PDF and web chunks (`premise`) and `ClaimExtractionService`-shaped atomic claims (`hypothesis`).
2. **`general_benchmark` (Out-of-domain / academic reference track):** Standard public NLI benchmarks (MultiNLI, ANLI) reported strictly separately to verify general NLI behavior and adversarial robustness without conflating sentence-pair benchmarks with VeriDoc's chunk-to-claim domain.
3. **`supplementary_diagnostic` (Diagnostic slice track):** Curated diagnostic examples (such as manually audited single-passage RAGTruth QA slices) used for targeted error inspection only, never treated as automatically converted NLI ground truth or primary selection proof.

---

## 2. Public Benchmark Research: MultiNLI, ANLI, and RAGTruth

All external datasets must remain local under git-ignored `benchmarks/datasets/` and must **never** be committed to the Git repository.

### A. MultiNLI (`nyu-mll/multi_nli` — Williams, Nangia & Bowman, NAACL 2018)
- **Genres:** 10 written and spoken English genres (`government`, `slate`, `oup`, `travel`, `fiction`, `letters`, `nineeleven`, `telephone`, `facetoface`, `verbatim`).
- **Licensing:** Mixed permissive corpus license — the majority falls under the **Open American National Corpus (OANC)** license (`government` and `nineeleven` include public-domain US government text), while parts of `fiction` use **CC BY-SA 3.0** / **CC BY 3.0** and `oup`/`slate` carry publisher attribution/redistribution caveats. Keep files local and git-ignored; do not redistribute raw rows in the repository.
- **Training-contamination warning:** Both `cross-encoder/nli-MiniLM2-L6-H768` and `cross-encoder/nli-deberta-v3-small` explicitly list **`["SNLI", "MultiNLI"]`** in `published_training_data`.
  - **`MultiNLI train` is strictly forbidden** (direct training-set memorization).
  - `validation_matched` and `validation_mismatched` may only be used under `track="general_benchmark"` as an **in-distribution sanity baseline**, never as out-of-distribution generalization evidence.
- **Reproducibility:** Record exact Hugging Face dataset revision commit SHA, split name (`validation_matched` / `validation_mismatched`), deterministic sampling seed (if subsampled), excluded `-` (no-consensus gold label) rows, and resulting file SHA-256.

### B. Adversarial NLI (`facebook/anli` — Nie et al., ACL 2020, Rounds R1–R3)
- **Structure:** Iterative human-and-model-in-the-loop adversarial premises (multi-sentence Wikipedia, news, court/procedural passages in R1/R2/R3) paired with single-sentence hypotheses. Closer in premise length and lexical-overlap difficulty to VeriDoc 800-character chunks than single-sentence SNLI/MNLI.
- **Out-of-distribution value:** Neither pinned candidate lists ANLI in `published_training_data`, making `test_r1..r3` (`held_out_test`) and `dev_r1..r3` (`calibration`) genuine out-of-distribution stress tests under `track="general_benchmark"`.
- **Licensing warning (`CC-BY-NC-4.0`):** ANLI is licensed under **Creative Commons Attribution-NonCommercial 4.0 International (`CC-BY-NC-4.0`)**.
  - **Restriction:** May **not** be redistributed in the repository, bundled into a commercial product, or used to train/tune weights or ship commercial calibration parameters if VeriDoc is distributed commercially. Keep local-only for non-commercial academic/engineering benchmarking, and calibrate any shipped VeriDoc policy exclusively on clean `veridoc_domain` data.
- **Reproducibility:** Pin exact `facebook/anli` dataset commit SHA, round (`r1`, `r2`, `r3`), split (`dev_r*` → `calibration`, `test_r*` → `held_out_test`), `uid` as `example_id`, and local file SHA-256.

### C. RAGTruth (`ParticleMedia/RAGTruth` — Wu et al., ACL 2024)
- **Licensing:** Repository and span annotations are **MIT License**, but underlying source prompts draw from MS MARCO, CNN/DailyMail, and Yelp Open Dataset (which carry non-commercial / research terms). Keep local and git-ignored.
- **Why automatic NLI conversion is rejected:**
  1. Annotations mark sub-sentence hallucination spans (`Evident/Subtle Conflict`, `Evident/Subtle Baseless Info`) across multi-passage RAG prompts (frequently `> 512` tokens), not single-chunk `(<= 512 token)` premise/hypothesis pairs.
  2. Unannotated sentences include discourse framing and multi-chunk syntheses; auto-labelling them `entailment` against individual chunks manufactures false ground truth.
  3. Extracted sentences often contain unresolved cross-sentence pronouns (*"It"*, *"The report"*).
- **Approved role:** `track="supplementary_diagnostic"` **only**, restricted to human-audited single-passage QA examples that fit within 512 combined tokens and have manually verified 3-way NLI labels.

---

## 3. Human-Verified `veridoc_domain` Dataset Design

### Required Schema (JSONL or UTF-8 CSV)

Every record must provide all nine fields:

| Field | Type / Allowed Values | Rules |
|---|---|---|
| `example_id` | Non-empty string (no surrounding whitespace) | Globally unique across all splits |
| `track` | `veridoc_domain` \| `general_benchmark` \| `supplementary_diagnostic` | Homogeneous within each file |
| `split` | `calibration` \| `held_out_test` | Stored in separate files; never mixed |
| `source_id` | Non-empty string | Identifies the source document/URL/context group for group-disjoint splitting |
| `category` | Non-empty string | Phenomenon slice tag (see table below) |
| `premise` | Non-empty string | Exact retrieved chunk text (**preserved verbatim**, never stripped) |
| `hypothesis` | Non-empty string | Exact extracted atomic claim text (**preserved verbatim**, never stripped) |
| `label` | `entailment` \| `contradiction` \| `neutral` | Lowercase 3-way NLI relationship |
| `provenance` | Non-empty string | Explicit origin/annotator version tag (e.g. `human_verified_veridoc_v1`) |

### Target Composition & Phenomenon Categories (`veridoc_domain`)

To exceed the 200-example pilot threshold (`PILOT_SAMPLE_WARNING_THRESHOLD = 200` per evaluated split), target **`>= 360` human-verified pairs** across **`>= 60` independent public-domain / permissive documents and web pages**:
- **`calibration` split (~40%, >= 140 pairs, >= 24 distinct `source_id`s):** Used for confidence/ECE inspection and future M1.4 threshold exploration.
- **`held_out_test` split (~60%, >= 220 pairs, >= 36 distinct `source_id`s):** Locked test split evaluated **once** per candidate model.

| `category` | Target Share | Expected Label(s) | Purpose in VeriDoc |
|---|---:|---|---|
| `direct_support` | 15% | `entailment` | Explicit factual statement present in chunk |
| `paraphrase_support` | 15% | `entailment` | Syntactic/lexical paraphrase without added claims |
| `numeric_date_mismatch` | 15% | `contradiction` | Altered numbers, percentages, years, units, or counts |
| `entity_negation_mismatch` | 15% | `contradiction` | Antonyms, explicit negation flips, swapped actors/locations |
| `high_overlap_neutral` | 15% | `neutral` | High cosine/lexical overlap with chunk, but specific claim unstated *(primary false-SUPPORTED trap)* |
| `extrinsic_hallucination` | 15% | `neutral` | Plausible AI addition completely absent from chunk |
| `quantifier_hedge_shift` | 10% | `neutral` / `contradiction` | *"some"* → *"all"*, *"may"* → *"always"*, or unresolved coreference |

### Split-Isolation vs. Within-Split Rules (Enforced in Code)
- **Within a single split (`validate_example_collection`):**
  - **Multiple distinct hypotheses per premise (and per `source_id`) are explicitly allowed** (for example, evaluating an entailed claim, a numeric contradiction, and a high-overlap neutral claim against the same evidence passage inside `held_out_test`).
  - Duplicate `example_id`s and exact normalized `(premise, hypothesis)` pair duplicates are rejected; high token-overlap pairs (`Jaccard >= 0.90` on both premise and hypothesis) are flagged in `near_duplicate_pairs` for review.
- **Across splits (`validate_split_isolation` between `calibration` and `held_out_test`):**
  1. **Zero ID or source overlap:** `calibration` and `held_out_test` cannot share any `example_id` or `source_id`.
  2. **Premise uniqueness across splits:** Identical normalized `premise` passages cannot appear in both splits.
  3. **Hypothesis uniqueness across splits:** Identical normalized `hypothesis` claims cannot appear in both splits.
  4. **Exact & near-duplicate pair exclusion across splits:** Neither exact normalized `(premise, hypothesis)` duplicates nor cross-split near-duplicate pairs (`Jaccard >= 0.90` on both premise and hypothesis) may cross the split boundary.

---

## 4. Metric & Calibration Conventions

1. **Overall `macro_f1`:** Unweighted arithmetic mean of F1 across all three NLI classes (`entailment`, `contradiction`, `neutral`).
2. **Category `macro_f1` (`per_category[cat]["macro_f1"]`):** Unweighted arithmetic mean of F1 across **only the active classes with non-zero gold support (`support > 0`) in that category**, reported alongside `class_support` and `active_classes`. Mispredictions into zero-support classes still lower active-class recall (and thus category `macro_f1`), while a 100%-accurate single-class category reports `1.0` rather than `0.3333`.
3. **Prediction consistency & deterministic ties:** `evaluate_predictions()` enforces probabilities in `[0.0, 1.0]` summing to `1.0 ± 1e-6`, and requires `predicted_label` to match the deterministic argmax with conservative tie-breaking (`neutral` > `contradiction` > `entailment`, identical to `NLIScores.predicted_label()`).
4. **Multiclass Brier score (`multiclass_brier_score`):** Defined as the **unnormalized sum of squared probability errors across the three classes**, averaged over $N$ examples:
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{c \in \{E, C, N\}} (p_{i,c} - y_{i,c})^2 \in [0.0, 2.0]$$
   (`0.0` = exact probability `1.0` on the true class; `2.0` = probability `1.0` assigned to an incorrect class).
5. **Isolated subprocess peak RSS:** By default, `evaluate_onnx_nli.py` executes each `(candidate, split)` run in a fresh Python subprocess (`isolated_subprocess_rss: true`) so `peak_rss_mb` and `peak_rss_delta_mb` are measured independently without prior-model memory contamination.

---

## 5. Running the Isolated M1.3 ONNX Evaluation Harness

From the repository root using the backend virtual environment (no PyTorch or Transformers needed):

```powershell
backend\.venv\Scripts\python.exe benchmarks\scripts\evaluate_onnx_nli.py `
  --candidates minilm deberta `
  --track veridoc_domain `
  --calibration-dataset benchmarks\datasets\veridoc_calibration.jsonl `
  --held-out-dataset benchmarks\datasets\veridoc_held_out_test.jsonl `
  --output-json benchmarks\results\m1_3_veridoc_domain.json `
  --output-markdown benchmarks\reports\m1_3_veridoc_domain.md
```

Run unit tests for the M1.3 metrics, validator, and harness:

```powershell
backend\.venv\Scripts\python.exe -m pytest benchmarks\tests -v
```
