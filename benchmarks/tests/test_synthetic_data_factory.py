"""Unit and integration tests for VeriDoc's automated synthetic evaluation data factory."""

from __future__ import annotations

from collections.abc import Sequence
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.schemas.verification import EvidenceItem, NLIResult, NLIScores  # noqa: E402
from evaluate_onnx_nli import evaluate_candidate_on_examples  # noqa: E402
from m1_3_dataset_validation import VERIDOC_DOMAIN_CATEGORIES  # noqa: E402
from nli_eval_metrics import load_and_validate_dataset, write_json_atomic  # noqa: E402
from run_synthetic_data_factory import (  # noqa: E402
    quarantine_cross_split_overlaps,
    validate_synthetic_manifest,
)
from synthetic_claim_transforms import (  # noqa: E402
    ProgrammaticCandidate,
    _try_entity_negation_mismatch,
    _try_numeric_date_mismatch,
    _try_quantifier_hedge_shift,
    generate_programmatic_candidates,
)
from synthetic_data_schema import (  # noqa: E402
    SourceDocumentRecord,
    SyntheticSchemaError,
    synthetic_record_to_m13_example,
    validate_synthetic_record,
    validate_synthetic_split_pair,
    write_records_jsonl_atomic,
)
from synthetic_qc_jury import (  # noqa: E402
    QCConfigurationError,
    decide_qc_outcome,
    evaluate_structural_and_context,
    run_independent_qc_jury,
)


def _sample_doc(
    source_id: str = "doc_cal_1",
    *,
    split: str = "calibration",
    title: str = "Wikipedia: Desalination",
    url: str = "https://en.wikipedia.org/w/index.php?oldid=1001",
    text: str | None = None,
) -> SourceDocumentRecord:
    body = text or (
        "In 2019, the municipal desalination facility treated 45 million liters of seawater "
        "prior to membrane remineralization. "
        "Reverse osmosis membranes require periodic chemical cleaning in order to prevent biofouling. "
        "Some coastal utilities combine thermal distillation with solar photovoltaics during peak summer demand. "
        "The primary intake manifold is located in deep offshore waters to minimize suspended sediment."
    )
    import hashlib

    return SourceDocumentRecord(
        source_id=source_id,
        split=split,
        domain_family="wikipedia_encyclopedic",
        source_title=title,
        source_url=url,
        source_revision="oldid:1001@2026-12-20T00:00:00Z",
        retrieval_date_utc="2026-12-20T18:00:00Z",
        license="CC-BY-SA-4.0",
        commercial_use_permitted=True,
        sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
        text=body,
    )


def _mini_factory_cfg() -> dict:
    return {
        "deterministic_seed": 42,
        "chunking": {"chunk_size": 760, "chunk_overlap": 100, "max_chunks_per_document": 4},
        "qc_thresholds": {
            "base_claim_min_entailment_prob": 0.55,
            "target_label_min_prob": 0.55,
            "target_label_min_margin": 0.15,
            "min_entailment_drop_on_shift": 0.35,
            "max_judge_tokens": 480,
            "embedding_similarity_bounds": {c: [0.25, 1.0] for c in VERIDOC_DOMAIN_CATEGORIES},
        },
        "forbidden_candidate_models": [
            "cross-encoder/nli-MiniLM2-L6-H768",
            "cross-encoder/nli-deberta-v3-small",
        ],
    }


def _judge_cfgs() -> tuple[dict, dict]:
    return (
        {
            "evaluator_id": "judge_a",
            "model_id": "Xenova/DeBERTa-v3-base-mnli-fever-anli",
            "model_revision": "72a1ce83a0144efaf828b3c3844320a61197a53d",
        },
        {
            "evaluator_id": "judge_b",
            "model_id": "Xenova/distilbert-base-uncased-mnli",
            "model_revision": "fddd480db7392a87114a6813c6acb5ede13ff4ee",
        },
    )


class _StubEvalProvider:
    def evaluate(
        self, claim_text: str, evidence: Sequence[EvidenceItem]
    ) -> tuple[NLIResult, ...]:
        scores = NLIScores(entailment=0.75, contradiction=0.15, neutral=0.10)
        return tuple(
            NLIResult(
                evidence_id=e.evidence_id,
                scores=scores,
                predicted_label=scores.predicted_label(),
                model_id="stub/model",
                model_revision="a" * 40,
            )
            for e in evidence
        )


class SyntheticDataFactoryTests(unittest.TestCase):
    def test_programmatic_transforms_cover_all_7_categories_with_disjoint_templates(self):
        cal_doc = _sample_doc("doc_cal", split="calibration")
        test_doc = _sample_doc(
            "doc_test",
            split="held_out_test",
            title="Wikipedia: Pumped Hydroelectricity",
            url="https://en.wikipedia.org/w/index.php?oldid=2002",
            text=(
                "Pumped hydroelectric reservoirs store 80 megawatts of grid power during low nighttime demand. "
                "Penstock steel conduits are used for routing high-pressure water between upper and lower basins. "
                "Several alpine stations operate reversible Francis turbines throughout winter peak periods. "
                "The turbine hall allows automated frequency regulation within ten seconds of dispatch."
            ),
        )
        cands = generate_programmatic_candidates([cal_doc, test_doc], factory_config=_mini_factory_cfg())
        cal_cats = {c.category for c in cands if c.source.split == "calibration"}
        test_cats = {c.category for c in cands if c.source.split == "held_out_test"}
        self.assertEqual(cal_cats, set(VERIDOC_DOMAIN_CATEGORIES))
        self.assertEqual(test_cats, set(VERIDOC_DOMAIN_CATEGORIES))

        cal_tpls = {
            c.transformation_metadata["template_id"]
            for c in cands
            if c.source.split == "calibration"
        }
        test_tpls = {
            c.transformation_metadata["template_id"]
            for c in cands
            if c.source.split == "held_out_test"
        }
        self.assertEqual(cal_tpls & test_tpls, set())

        # Determinism check: identical inputs + seed produce identical candidates.
        cands_repeat = generate_programmatic_candidates(
            [cal_doc, test_doc], factory_config=_mini_factory_cfg()
        )
        self.assertEqual([c.hypothesis for c in cands], [c.hypothesis for c in cands_repeat])

    def test_numeric_hedges_and_existential_subcontrary_traps_are_blocked(self):
        # "approximately 45 million" must not undergo numeric contradiction perturbation
        hedged = "The plant processed approximately 45 million liters of water."
        self.assertIsNone(
            _try_numeric_date_mismatch(hedged, premise=hedged, split="calibration")
        )
        # If mutated year already exists elsewhere in the chunk, numeric perturbation must abort
        multi_year_premise = (
            "In 2019, the agency adopted the revised telemetry standard. "
            "Earlier archival drafts from 2008 were retired."
        )
        self.assertIsNone(
            _try_numeric_date_mismatch(
                "In 2019, the agency adopted the revised telemetry standard.",
                premise=multi_year_premise,
                split="calibration",  # 2019 - 11 == 2008 collides with premise!
            )
        )
        # "Some utilities are regulated." -> negating verb creates subcontrary ("Some are not"), so must return None
        existential = "Some regional utilities are regulated by maritime boards."
        self.assertIsNone(
            _try_entity_negation_mismatch(existential, premise=existential, split="held_out_test")
        )
        # Capitalized month "May" must NEVER be matched as modal verb "may" in quantifier_hedge_shift
        month_may = "On May 13, 2025, the agency issued the final safety directive."
        self.assertIsNone(
            _try_quantifier_hedge_shift(month_may, premise=month_may, split="calibration")
        )

    def test_epistemic_honesty_and_candidate_exclusion_guards(self):
        doc = _sample_doc()
        cands = generate_programmatic_candidates([doc], factory_config=_mini_factory_cfg())
        cand = next(c for c in cands if c.category == "numeric_date_mismatch")
        s_ok, s_eval = evaluate_structural_and_context(
            cand, evaluator_id="struct_v1", version="1.0.0"
        )
        self.assertTrue(s_ok)

        ja, jb = _judge_cfgs()
        base_ok_pred = {
            "probabilities": {"entailment": 0.92, "contradiction": 0.03, "neutral": 0.05},
            "predicted_label": "entailment",
            "top_probability": 0.92,
            "margin": 0.87,
        }
        contra_ok_pred = {
            "probabilities": {"entailment": 0.02, "contradiction": 0.91, "neutral": 0.07},
            "predicted_label": "contradiction",
            "top_probability": 0.91,
            "margin": 0.84,
        }
        sem_eval = {
            "evaluator_id": "sem_v1",
            "model_id": "ollama/nomic-embed-text",
            "model_revision": "local",
            "passed": True,
            "predicted_label": "contradiction",
            "confidence": 0.88,
            "rationale": "cosine=0.88 within bounds.",
        }

        accepted_rec = decide_qc_outcome(
            cand,
            structural_passed=True,
            structural_eval=s_eval,
            semantic_passed=True,
            semantic_eval=sem_eval,
            nli_judge_outputs=[(ja, base_ok_pred, contra_ok_pred), (jb, base_ok_pred, contra_ok_pred)],
            qc_thresholds=_mini_factory_cfg()["qc_thresholds"],
        )
        self.assertEqual(accepted_rec.quality_control_status, "accepted")
        self.assertEqual(
            accepted_rec.label_origin, "programmatic_transformation_ai_qc_verified"
        )

        # Claiming human_verified on synthetic record MUST raise SyntheticSchemaError.
        for bad_origin in ("human_verified", "original_human_labelled", "human_reviewed_v1"):
            tampered = accepted_rec.to_dict()
            tampered["label_origin"] = bad_origin
            with self.assertRaisesRegex(SyntheticSchemaError, "human"):
                validate_synthetic_record(tampered)

        # Including MiniLM or DeBERTa-v3-small as a QC evaluator MUST raise SyntheticSchemaError / QCConfigurationError.
        for forbidden_model in (
            "cross-encoder/nli-MiniLM2-L6-H768",
            "cross-encoder/nli-deberta-v3-small",
        ):
            tampered = accepted_rec.to_dict()
            tampered["evaluator_metadata"] = copy.deepcopy(accepted_rec.evaluator_metadata)
            tampered["evaluator_metadata"]["evaluators"][2]["model_id"] = forbidden_model
            with self.assertRaisesRegex(SyntheticSchemaError, "forbidden"):
                validate_synthetic_record(tampered)

            bad_cfg = _mini_factory_cfg()
            bad_cfg["independent_qc_judges"] = {
                "structural_judge": {"evaluator_id": "s", "version": "1"},
                "ollama_embedding_judge": {
                    "evaluator_id": "o",
                    "base_url": "http://localhost:11434",
                    "model_id": "nomic-embed-text",
                    "expected_dimensions": 768,
                    "batch_size": 8,
                },
                "onnx_nli_judges": [
                    {"evaluator_id": "j1", "model_id": forbidden_model, "model_revision": "1"},
                    {"evaluator_id": "j2", "model_id": "Xenova/distilbert-base-uncased-mnli", "model_revision": "2"},
                ],
            }
            with self.assertRaises(QCConfigurationError):
                run_independent_qc_jury([cand], factory_config=bad_cfg)

    def test_qc_jury_quarantines_disagreements_and_rejects_failed_anchors_or_structure(self):
        doc = _sample_doc()
        cands = generate_programmatic_candidates([doc], factory_config=_mini_factory_cfg())
        cand = next(c for c in cands if c.category == "numeric_date_mismatch")
        _, s_eval = evaluate_structural_and_context(cand, evaluator_id="s", version="1")
        ja, jb = _judge_cfgs()
        thresholds = _mini_factory_cfg()["qc_thresholds"]

        base_ok = {
            "probabilities": {"entailment": 0.90, "contradiction": 0.04, "neutral": 0.06},
            "predicted_label": "entailment",
            "top_probability": 0.90,
            "margin": 0.84,
        }
        contra_ok = {
            "probabilities": {"entailment": 0.05, "contradiction": 0.85, "neutral": 0.10},
            "predicted_label": "contradiction",
            "top_probability": 0.85,
            "margin": 0.75,
        }
        neutral_disagree = {
            "probabilities": {"entailment": 0.05, "contradiction": 0.25, "neutral": 0.70},
            "predicted_label": "neutral",
            "top_probability": 0.70,
            "margin": 0.45,
        }
        low_conf_contra = {
            "probabilities": {"entailment": 0.10, "contradiction": 0.48, "neutral": 0.42},
            "predicted_label": "contradiction",
            "top_probability": 0.48,
            "margin": 0.06,
        }
        base_not_entailed = {
            "probabilities": {"entailment": 0.20, "contradiction": 0.10, "neutral": 0.70},
            "predicted_label": "neutral",
            "top_probability": 0.70,
            "margin": 0.50,
        }

        # 1. Judge disagreement -> quarantined
        q_rec = decide_qc_outcome(
            cand,
            structural_passed=True,
            structural_eval=s_eval,
            semantic_passed=True,
            semantic_eval=None,
            nli_judge_outputs=[(ja, base_ok, contra_ok), (jb, base_ok, neutral_disagree)],
            qc_thresholds=thresholds,
        )
        self.assertEqual(q_rec.quality_control_status, "quarantined")
        self.assertEqual(
            q_rec.evaluator_metadata["decision_reason"],
            "independent_nli_judge_disagreement",
        )
        with self.assertRaises(SyntheticSchemaError):
            synthetic_record_to_m13_example(q_rec)

        # 2. Low-confidence / ambiguous consensus -> quarantined
        ambig_rec = decide_qc_outcome(
            cand,
            structural_passed=True,
            structural_eval=s_eval,
            semantic_passed=True,
            semantic_eval=None,
            nli_judge_outputs=[(ja, base_ok, low_conf_contra), (jb, base_ok, contra_ok)],
            qc_thresholds=thresholds,
        )
        self.assertEqual(ambig_rec.quality_control_status, "quarantined")
        self.assertEqual(
            ambig_rec.evaluator_metadata["decision_reason"],
            "ambiguous_or_low_confidence_consensus",
        )

        # 3. Both judges say base anchor is NOT entailed -> rejected
        rej_base = decide_qc_outcome(
            cand,
            structural_passed=True,
            structural_eval=s_eval,
            semantic_passed=True,
            semantic_eval=None,
            nli_judge_outputs=[
                (ja, base_not_entailed, contra_ok),
                (jb, base_not_entailed, contra_ok),
            ],
            qc_thresholds=thresholds,
        )
        self.assertEqual(rej_base.quality_control_status, "rejected")
        self.assertEqual(
            rej_base.evaluator_metadata["decision_reason"],
            "base_anchor_not_entailed_by_premise",
        )

        # 4. Dangling pronoun hypothesis -> rejected by StructuralContextJudge
        bad_cand = ProgrammaticCandidate(
            example_id="bad_pronoun",
            source=doc,
            chunk_index=0,
            premise=cand.premise,
            hypothesis="It treated 99 million liters of seawater in 2008.",
            gold_label="contradiction",
            category="numeric_date_mismatch",
            generation_method=cand.generation_method,
            transformation_metadata=cand.transformation_metadata,
        )
        bad_ok, bad_eval = evaluate_structural_and_context(
            bad_cand, evaluator_id="s", version="1"
        )
        self.assertFalse(bad_ok)
        self.assertIn("insufficient_self_contained_context", bad_eval["rationale"])

    def test_cross_split_leakage_quarantine_and_m13_harness_integration(self):
        cal_doc = _sample_doc("doc_cal", split="calibration")
        test_doc = _sample_doc(
            "doc_test",
            split="held_out_test",
            title="Wikipedia: Pumped Hydroelectricity",
            url="https://en.wikipedia.org/w/index.php?oldid=2002",
            text=(
                "Pumped hydroelectric reservoirs store 80 megawatts of grid power during low nighttime demand. "
                "Penstock steel conduits are used for routing high-pressure water between upper and lower basins. "
                "Several alpine stations operate reversible Francis turbines throughout winter peak periods. "
                "The turbine hall allows automated frequency regulation within ten seconds of dispatch."
            ),
        )
        cands = generate_programmatic_candidates([cal_doc, test_doc], factory_config=_mini_factory_cfg())
        ja, jb = _judge_cfgs()
        thresholds = _mini_factory_cfg()["qc_thresholds"]

        records = []
        for cand in cands:
            s_ok, s_eval = evaluate_structural_and_context(cand, evaluator_id="s", version="1")
            base_ok = {
                "probabilities": {"entailment": 0.94, "contradiction": 0.03, "neutral": 0.03},
                "predicted_label": "entailment",
                "top_probability": 0.94,
                "margin": 0.91,
            }
            probs = {"entailment": 0.03, "contradiction": 0.03, "neutral": 0.03}
            probs[cand.gold_label] = 0.94
            trans_ok = {
                "probabilities": probs,
                "predicted_label": cand.gold_label,
                "top_probability": 0.94,
                "margin": 0.91,
            }
            records.append(
                decide_qc_outcome(
                    cand,
                    structural_passed=s_ok,
                    structural_eval=s_eval,
                    semantic_passed=True,
                    semantic_eval=None,
                    nli_judge_outputs=[(ja, base_ok, trans_ok), (jb, base_ok, trans_ok)],
                    qc_thresholds=thresholds,
                )
            )

        # Inject a paraphrased duplicate of a held_out_test hypothesis into calibration
        test_sample = next(r for r in records if r.split == "held_out_test")
        leaking_cal_dict = next(r for r in records if r.split == "calibration").to_dict()
        leaking_cal_dict["example_id"] = "vdsyn_cal_leak99"
        leaking_cal_dict["hypothesis"] = test_sample.hypothesis
        leaking_cal = validate_synthetic_record(leaking_cal_dict)

        cleaned = quarantine_cross_split_overlaps(list(records) + [leaking_cal])
        quarantined_leak = next(r for r in cleaned if r.example_id == "vdsyn_cal_leak99")
        self.assertEqual(quarantined_leak.quality_control_status, "quarantined")

        accepted = [r for r in cleaned if r.quality_control_status == "accepted"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cal_path = tmp_dir / "cal.jsonl"
            test_path = tmp_dir / "test.jsonl"
            cal_rows = [
                {
                    "example_id": ex.example_id,
                    "track": ex.track,
                    "split": ex.split,
                    "source_id": ex.source_id,
                    "category": ex.category,
                    "premise": ex.premise,
                    "hypothesis": ex.hypothesis,
                    "label": ex.label,
                    "provenance": ex.provenance,
                }
                for r in accepted
                if r.split == "calibration"
                for ex in (synthetic_record_to_m13_example(r),)
            ]
            test_rows = [
                {
                    "example_id": ex.example_id,
                    "track": ex.track,
                    "split": ex.split,
                    "source_id": ex.source_id,
                    "category": ex.category,
                    "premise": ex.premise,
                    "hypothesis": ex.hypothesis,
                    "label": ex.label,
                    "provenance": ex.provenance,
                }
                for r in accepted
                if r.split == "held_out_test"
                for ex in (synthetic_record_to_m13_example(r),)
            ]
            cal_sha, cal_sz = write_records_jsonl_atomic(cal_path, cal_rows)
            test_sha, test_sz = write_records_jsonl_atomic(test_path, test_rows)

            audit = validate_synthetic_split_pair(
                accepted_records=accepted,
                calibration_m13_path=cal_path,
                held_out_m13_path=test_path,
                require_all_seven_categories=True,
            )
            self.assertEqual(audit["shared_template_count"], 0)

            # Verify Template Leakage rejection if a template_id crosses splits
            tampered_rec_dict = accepted[0].to_dict()
            other_split_tpl = next(
                r.transformation_metadata["template_id"]
                for r in accepted
                if r.split != accepted[0].split
            )
            tampered_rec_dict["transformation_metadata"] = dict(
                tampered_rec_dict["transformation_metadata"],
                template_id=other_split_tpl,
            )
            bad_accepted = [validate_synthetic_record(tampered_rec_dict)] + list(accepted[1:])
            with self.assertRaisesRegex(SyntheticSchemaError, "Template leakage"):
                validate_synthetic_split_pair(
                    accepted_records=bad_accepted,
                    calibration_m13_path=cal_path,
                    held_out_m13_path=test_path,
                )

            # Verify Manifest verification and evaluate_onnx_nli compatibility
            man_path = tmp_dir / "synthetic_dataset_manifest.json"
            write_json_atomic(
                man_path,
                {
                    "schema_version": 1,
                    "is_human_verified": False,
                    "candidate_models_excluded_from_qc": [
                        "cross-encoder/nli-MiniLM2-L6-H768",
                        "cross-encoder/nli-deberta-v3-small",
                    ],
                    "counts": {
                        "total_generated": len(cleaned),
                        "accepted": len(accepted),
                        "quarantined": 1,
                        "rejected": 0,
                    },
                    "files": {
                        "cal": {"local_path": "cal.jsonl", "sha256": cal_sha, "byte_size": cal_sz},
                        "test": {"local_path": "test.jsonl", "sha256": test_sha, "byte_size": test_sz},
                    },
                },
            )
            self.assertEqual(validate_synthetic_manifest(man_path)["verified_file_count"], 2)

            loaded_test, _ = load_and_validate_dataset(
                test_path, expected_track="veridoc_domain", expected_split="held_out_test"
            )
            harness_res = evaluate_candidate_on_examples(_StubEvalProvider(), loaded_test)
            self.assertEqual(harness_res["scored_count"], len(test_rows))


if __name__ == "__main__":
    unittest.main()
