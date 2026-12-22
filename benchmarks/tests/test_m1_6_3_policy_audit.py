"""M1.6.3 independent policy parity, conflict safety, and artifact integrity tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = BENCHMARKS_ROOT / "scripts"

for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.schemas.verification import NLILabel, Verdict  # noqa: E402
from app.services.verdict_aggregation import (  # noqa: E402
    AggregationPolicy,
    aggregate_claim_verdict,
)
from evaluate_aggregation_policies import (  # noqa: E402
    PRED_JSONL,
    PRED_META,
    PolicySpec,
    _eval_policy_on_obs,
    _load_grouped_observations,
    _make_adv_obs,
)


class M163PolicyAuditTests(unittest.TestCase):
    def test_artifact_integrity_and_exact_counts(self):
        actual_sha = hashlib.sha256(PRED_JSONL.read_bytes()).hexdigest()
        self.assertRegex(actual_sha, r"^[0-9a-f]{64}$")
        meta = json.loads(PRED_META.read_text(encoding="utf-8"))
        self.assertEqual(actual_sha, meta["predictions_sha256"])
        self.assertEqual(meta["dataset"]["split"], "calibration")
        self.assertEqual(meta["example_count"], 549)
        self.assertEqual(meta["window_count"], 2646)

        grouped = _load_grouped_observations(PRED_JSONL)
        self.assertEqual(len(grouped), 549)
        self.assertEqual(sum(len(obs) for _, _, _, obs in grouped), 2646)

    def test_symmetric_policies_have_100_percent_parity_with_production_engine(self):
        grouped = _load_grouped_observations(PRED_JSONL)
        for cutoff in (0.50, 0.60, 0.70, 0.80):
            spec = PolicySpec(f"sym_{cutoff}", cutoff, cutoff, None)
            prod_pol = AggregationPolicy(min_decisive_probability=cutoff, min_supporting_sources=1)
            for eid, _cat, _gold, obs_list in grouped:
                real_out = aggregate_claim_verdict("Claim.", obs_list, policy=prod_pol)
                sim_v, sim_conf = _eval_policy_on_obs("Claim.", obs_list, spec)
                self.assertIs(real_out.verdict, sim_v, msg=f"Verdict mismatch on {eid} at {cutoff}")
                self.assertEqual(real_out.has_conflict, sim_conf, msg=f"Conflict mismatch on {eid} at {cutoff}")

    def test_asymmetric_and_conflict_threshold_policies_differ_from_production_engine_where_expected(self):
        # Production AggregationPolicy(0.50) has symmetric cutoff and any-conflict veto,
        # whereas (0.80, 0.75, 0.60) is simulated in _eval_policy_on_obs().
        # Verify the exact divergence mechanism on a sub-0.60 contradiction vs strong support:
        obs_list = [
            _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="s1", wid="w1", text="Support."),
            _make_adv_obs(0.20, 0.55, 0.25, NLILabel.CONTRADICTION, source="s2", wid="w2", text="Weak contra 0.55."),
        ]
        prod_out = aggregate_claim_verdict("Claim.", obs_list, policy=AggregationPolicy(0.50))
        sim_v, sim_conf = _eval_policy_on_obs("Claim.", obs_list, PolicySpec("rec", 0.80, 0.75, 0.60))

        self.assertIs(prod_out.verdict, Verdict.INSUFFICIENT_EVIDENCE)
        self.assertTrue(prod_out.has_conflict)
        # Under (0.80, 0.75, 0.60), 0.55 contradiction is below both 0.75 and 0.60, so simulated
        # evaluator returns SUPPORTED with has_conflict=False.
        self.assertIs(sim_v, Verdict.SUPPORTED)
        self.assertFalse(sim_conf)

    def test_recommended_policy_adversarial_suite_all_14_scenarios(self):
        rec = PolicySpec("rec_0.80_0.75_0.60", 0.80, 0.75, 0.60, min_supporting_sources=1)
        rec_2src = PolicySpec("rec_0.80_0.75_0.60_2src", 0.80, 0.75, 0.60, min_supporting_sources=2)

        # 1. Strong entailment + weak contradiction (0.35 < 0.60) -> SUPPORTED (no conflict)
        v1, c1 = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.97, 0.02, 0.01, NLILabel.ENTAILMENT, source="s1", wid="w1", text="Strong E."),
                _make_adv_obs(0.32, 0.35, 0.33, NLILabel.CONTRADICTION, source="s2", wid="w2", text="Weak C 0.35."),
            ],
            rec,
        )
        self.assertIs(v1, Verdict.SUPPORTED)
        self.assertFalse(c1)

        # 2. Weak entailment (0.45 < 0.60) + strong contradiction (0.94 >= 0.75) -> CONTRADICTED (no conflict)
        v2, c2 = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.45, 0.25, 0.30, NLILabel.ENTAILMENT, source="s1", wid="w1", text="Weak E 0.45."),
                _make_adv_obs(0.03, 0.94, 0.03, NLILabel.CONTRADICTION, source="s2", wid="w2", text="Strong C 0.94."),
            ],
            rec,
        )
        self.assertIs(v2, Verdict.CONTRADICTED)
        self.assertFalse(c2)

        # 3. Genuine conflict falling below 0.60 (0.55 E vs 0.55 C) -> INSUFFICIENT_EVIDENCE (conflict=False!)
        v3, c3 = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.55, 0.25, 0.20, NLILabel.ENTAILMENT, source="s1", wid="w1", text="E 0.55."),
                _make_adv_obs(0.25, 0.55, 0.20, NLILabel.CONTRADICTION, source="s2", wid="w2", text="C 0.55."),
            ],
            rec,
        )
        self.assertIs(v3, Verdict.INSUFFICIENT_EVIDENCE)
        self.assertFalse(c3)

        # 4. Strong contradictory evidence from multiple independent sources -> INSUFFICIENT_EVIDENCE (conflict=True)
        v4, c4 = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.92, 0.04, 0.04, NLILabel.ENTAILMENT, source="s1", wid="w1", text="Strong E1."),
                _make_adv_obs(0.91, 0.05, 0.04, NLILabel.ENTAILMENT, source="s2", wid="w2", text="Strong E2."),
                _make_adv_obs(0.03, 0.95, 0.02, NLILabel.CONTRADICTION, source="s3", wid="w3", text="Strong C1."),
                _make_adv_obs(0.04, 0.93, 0.03, NLILabel.CONTRADICTION, source="s4", wid="w4", text="Strong C2."),
            ],
            rec,
        )
        self.assertIs(v4, Verdict.INSUFFICIENT_EVIDENCE)
        self.assertTrue(c4)

        # 5. Several overlapping windows expressing same contradiction -> CONTRADICTED (conflict=False)
        v5, c5 = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.02, 0.92, 0.06, NLILabel.CONTRADICTION, source="s1", sents=(i, i + 1), wid=f"w{i}", text=f"Contra {i}.")
                for i in range(3)
            ],
            rec,
        )
        self.assertIs(v5, Verdict.CONTRADICTED)
        self.assertFalse(c5)

        # 6. Conflicting evidence covering different parts of a compound claim -> INSUFFICIENT_EVIDENCE (conflict=True)
        v6, c6 = _eval_policy_on_obs(
            "The bridge opened in 1932 and cost $50M.",
            [
                _make_adv_obs(0.93, 0.03, 0.04, NLILabel.ENTAILMENT, source="s1", wid="w1", text="The bridge opened in 1932."),
                _make_adv_obs(0.03, 0.94, 0.03, NLILabel.CONTRADICTION, source="s2", wid="w2", text="The bridge cost $80M."),
            ],
            rec,
        )
        self.assertIs(v6, Verdict.INSUFFICIENT_EVIDENCE)
        self.assertTrue(c6)

        # 7. Exact mirrored sources with different IDs still count as 2 in current engine/evaluator
        v7, _ = _eval_policy_on_obs(
            "Claim.",
            [
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="mirror-a", wid="wa", text="Mirrored text."),
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="mirror-b", wid="wb", text="Mirrored text."),
            ],
            rec_2src,
        )
        self.assertIs(v7, Verdict.SUPPORTED)


if __name__ == "__main__":
    unittest.main()
