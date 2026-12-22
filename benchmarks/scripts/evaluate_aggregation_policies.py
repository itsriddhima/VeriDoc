"""M1.6.2 quantitative aggregation-policy sweep & adversarial evaluation (calibration ONLY).

Loads persisted per-window MiniLM window_2 predictions from M1.6.2, verifies
checksums and calibration-split identity, and evaluates:
1. Symmetric decisive cutoffs (0.50, 0.60, 0.70, 0.80) using the REAL
   ``aggregate_claim_verdict()`` from ``backend/app/services/verdict_aggregation.py``.
2. Asymmetric support/contradiction cutoffs and minimum conflict-trigger
   thresholds (none, 0.40, 0.50, 0.60) using an isolated benchmark-only
   reference function that is verified for 100% parity against the real engine
   on every symmetric policy.
3. All 8 required adversarial scenarios.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

BENCHMARKS_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCHMARKS_ROOT.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = Path(__file__).resolve().parent

for _path in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from app.schemas.verification import (  # noqa: E402
    EvidenceItem,
    NLILabel,
    NLIResult,
    NLIScores,
    Verdict,
)
from app.services.vector_store import RetrievedPassage  # noqa: E402
from app.services.verdict_aggregation import (  # noqa: E402
    AggregationPolicy,
    WindowNLIObservation,
    aggregate_claim_verdict,
)
from nli_eval_metrics import load_json_file, write_json_atomic  # noqa: E402

PRED_JSONL = BENCHMARKS_ROOT / "results" / "m1_6_2_calibration_window2_predictions.jsonl"
PRED_META = BENCHMARKS_ROOT / "results" / "m1_6_2_calibration_window2_predictions.meta.json"
OUT_REPORT = BENCHMARKS_ROOT / "results" / "m1_6_2_policy_evaluation.json"

GOLD_TO_VERDICT = {
    "entailment": Verdict.SUPPORTED,
    "contradiction": Verdict.CONTRADICTED,
    "neutral": Verdict.INSUFFICIENT_EVIDENCE,
}
VERDICT_ORDER = (
    Verdict.SUPPORTED,
    Verdict.CONTRADICTED,
    Verdict.INSUFFICIENT_EVIDENCE,
)


@dataclass(frozen=True)
class PolicySpec:
    name: str
    min_support_prob: float
    min_contra_prob: float
    min_conflict_prob: float | None  # None == any stance label triggers conflict
    min_supporting_sources: int = 1


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_grouped_observations(
    jsonl_path: Path,
) -> list[tuple[str, str, str, list[WindowNLIObservation]]]:
    """Return list of (example_id, category, gold_label, observations)."""
    groups: dict[str, tuple[str, str, str, list[WindowNLIObservation]]] = {}
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            ev = EvidenceItem.from_retrieved_passage(
                RetrievedPassage(
                    text=r["window_text"],
                    source_type=r["source_type"],
                    source_id=r["source_id"],
                    chunk_index=r["chunk_index"],
                    score=1.0,
                    locator_type="evidence_window",
                    locator={
                        "window_id": r["window_id"],
                        "original_evidence_id": r["parent_evidence_id"],
                        "sentence_indices": r["sentence_indices"],
                        "strategy": r["strategy"],
                        "is_overlapping": r["is_overlapping"],
                    },
                )
            )
            nli_res = NLIResult(
                evidence_id=ev.evidence_id,
                scores=NLIScores(
                    entailment=r["entailment"],
                    contradiction=r["contradiction"],
                    neutral=r["neutral"],
                ),
                predicted_label=NLILabel(r["predicted_label"]),
                model_id=r["model_id"],
                model_revision=r["model_revision"],
            )
            obs = WindowNLIObservation(
                window_id=r["window_id"],
                parent_evidence_id=r["parent_evidence_id"],
                source_type=r["source_type"],
                source_id=r["source_id"],
                chunk_index=r["chunk_index"],
                sentence_indices=tuple(r["sentence_indices"]),
                text=r["window_text"],
                nli_result=nli_res,
                evidence=ev,
            )
            eid = r["example_id"]
            if eid not in groups:
                groups[eid] = (r["claim_text"], r["category"], r["gold_label"], [])
            groups[eid][3].append(obs)
    return [(eid, cat, gold, obs_list) for eid, (_c, cat, gold, obs_list) in sorted(groups.items())]


def _eval_policy_on_obs(
    claim_text: str,
    observations: list[WindowNLIObservation],
    spec: PolicySpec,
) -> tuple[Verdict, bool]:
    """Isolated benchmark-only evaluator supporting asymmetric & conflict thresholds.

    Matches ``aggregate_claim_verdict()`` identically whenever
    ``min_support_prob == min_contra_prob`` and ``min_conflict_prob is None``.
    """
    # Collapse exact duplicates identically to production engine.
    seen_text: set[tuple[str, str, str]] = set()
    stances: list[tuple[str, str, NLILabel, float]] = []
    for o in observations:
        key = (o.source_type, o.source_id, " ".join(o.text.split()).strip())
        if key in seen_text:
            continue
        seen_text.add(key)
        s = o.nli_result.scores
        lbl = o.nli_result.predicted_label
        prob = {
            NLILabel.ENTAILMENT: s.entailment,
            NLILabel.CONTRADICTION: s.contradiction,
            NLILabel.NEUTRAL: s.neutral,
        }[lbl]
        stances.append((o.source_type, o.source_id, lbl, prob))

    entail = [st for st in stances if st[2] is NLILabel.ENTAILMENT]
    contra = [st for st in stances if st[2] is NLILabel.CONTRADICTION]

    # Determine which stances qualify to trigger a conflict.
    if spec.min_conflict_prob is None:
        conflict_e = entail
        conflict_c = contra
    else:
        conflict_e = [st for st in entail if st[3] >= spec.min_conflict_prob]
        conflict_c = [st for st in contra if st[3] >= spec.min_conflict_prob]

    has_conflict = bool(conflict_e and conflict_c)
    if has_conflict:
        return Verdict.INSUFFICIENT_EVIDENCE, True

    strong_e = [st for st in entail if st[3] >= spec.min_support_prob]
    strong_c = [st for st in contra if st[3] >= spec.min_contra_prob]
    support_sources = {(st[0], st[1]) for st in strong_e}

    # If a conflict exists only below min_conflict_prob, still resolve carefully:
    if spec.min_conflict_prob is not None and strong_e and strong_c:
        return Verdict.INSUFFICIENT_EVIDENCE, True

    if strong_e and not strong_c:
        if len(support_sources) >= spec.min_supporting_sources:
            return Verdict.SUPPORTED, False
        return Verdict.INSUFFICIENT_EVIDENCE, False
    if strong_c and not strong_e:
        return Verdict.CONTRADICTED, False
    return Verdict.INSUFFICIENT_EVIDENCE, False


def _compute_metrics(
    rows: list[tuple[str, str, Verdict, bool]]
) -> dict[str, Any]:
    """rows: (category, gold_label, pred_verdict, has_conflict)."""
    total = len(rows)
    counts: dict[Verdict, dict[Verdict, int]] = {
        g: {p: 0 for p in VERDICT_ORDER} for g in VERDICT_ORDER
    }
    conflicts = 0
    correct = 0
    by_cat: dict[str, list[tuple[Verdict, Verdict, bool]]] = defaultdict(list)

    for cat, gold_lbl, pred_v, has_conf in rows:
        gold_v = GOLD_TO_VERDICT[gold_lbl]
        counts[gold_v][pred_v] += 1
        if has_conf:
            conflicts += 1
        if gold_v is pred_v:
            correct += 1
        by_cat[cat].append((gold_v, pred_v, has_conf))

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    for v in VERDICT_ORDER:
        tp = counts[v][v]
        support = sum(counts[v].values())
        pred_tot = sum(counts[g][v] for g in VERDICT_ORDER)
        p = tp / pred_tot if pred_tot > 0 else 0.0
        r = tp / support if support > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        per_class[v.value] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        f1s.append(f1)

    non_sup = sum(counts[Verdict.CONTRADICTED].values()) + sum(
        counts[Verdict.INSUFFICIENT_EVIDENCE].values()
    )
    false_sup = (
        counts[Verdict.CONTRADICTED][Verdict.SUPPORTED]
        + counts[Verdict.INSUFFICIENT_EVIDENCE][Verdict.SUPPORTED]
    )
    non_con = sum(counts[Verdict.SUPPORTED].values()) + sum(
        counts[Verdict.INSUFFICIENT_EVIDENCE].values()
    )
    false_con = (
        counts[Verdict.SUPPORTED][Verdict.CONTRADICTED]
        + counts[Verdict.INSUFFICIENT_EVIDENCE][Verdict.CONTRADICTED]
    )
    abstentions = sum(counts[g][Verdict.INSUFFICIENT_EVIDENCE] for g in VERDICT_ORDER)
    decisive_preds = total - abstentions

    cat_metrics: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_cat.items()):
        n = len(items)
        acc = sum(1 for g, p, _ in items if g is p) / n
        fs = sum(1 for g, p, _ in items if g is not Verdict.SUPPORTED and p is Verdict.SUPPORTED)
        fc = sum(1 for g, p, _ in items if g is not Verdict.CONTRADICTED and p is Verdict.CONTRADICTED)
        ab = sum(1 for _, p, _ in items if p is Verdict.INSUFFICIENT_EVIDENCE)
        cf = sum(1 for _, _, c in items if c)
        cat_metrics[cat] = {
            "n": n,
            "accuracy": round(acc, 4),
            "false_supported": fs,
            "false_contradicted": fc,
            "abstentions": ab,
            "conflicts": cf,
        }

    return {
        "total": total,
        "accuracy": round(correct / total, 4),
        "macro_f1": round(sum(f1s) / 3.0, 4),
        "per_class": per_class,
        "false_supported_count": false_sup,
        "false_supported_rate": round(false_sup / non_sup, 4) if non_sup else 0.0,
        "false_contradicted_count": false_con,
        "false_contradicted_rate": round(false_con / non_con, 4) if non_con else 0.0,
        "abstention_count": abstentions,
        "abstention_rate": round(abstentions / total, 4),
        "coverage": round(decisive_preds / total, 4),
        "conflict_count": conflicts,
        "conflict_rate": round(conflicts / total, 4),
        "confusion_matrix": {
            g.value: {p.value: counts[g][p] for p in VERDICT_ORDER}
            for g in VERDICT_ORDER
        },
        "by_category": cat_metrics,
    }


def _make_adv_obs(
    e: float,
    c: float,
    n: float,
    label: NLILabel,
    *,
    source: str = "src-a",
    chunk: int = 0,
    sents: tuple[int, ...] = (0, 1),
    wid: str = "w1",
    text: str = "Evidence text.",
) -> WindowNLIObservation:
    ev = EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type="web",
            source_id=source,
            chunk_index=chunk,
            score=0.9,
            locator_type="evidence_window",
            locator={"window_id": wid},
        )
    )
    res = NLIResult(
        evidence_id=ev.evidence_id,
        scores=NLIScores(entailment=e, contradiction=c, neutral=n),
        predicted_label=label,
        model_id="m",
        model_revision="r",
    )
    return WindowNLIObservation(
        window_id=wid,
        parent_evidence_id=f"parent-{source}-{chunk}",
        source_type="web",
        source_id=source,
        chunk_index=chunk,
        sentence_indices=sents,
        text=text,
        nli_result=res,
        evidence=ev,
    )


def _run_adversarial_suite() -> list[dict[str, Any]]:
    pol_default = AggregationPolicy(min_decisive_probability=0.5, min_supporting_sources=1)
    pol_2src = AggregationPolicy(min_decisive_probability=0.5, min_supporting_sources=2)

    cases = [
        (
            "weak_contra_vs_multiple_strong_supports",
            pol_default,
            [_make_adv_obs(0.97, 0.02, 0.01, NLILabel.ENTAILMENT, source=f"s{i}", wid=f"w{i}", text=f"Strong support {i}.") for i in range(5)]
            + [_make_adv_obs(0.32, 0.35, 0.33, NLILabel.CONTRADICTION, source="dissent", wid="wd", text="Weak dissent.")],
        ),
        (
            "strong_contra_vs_multiple_strong_supports",
            pol_default,
            [_make_adv_obs(0.97, 0.02, 0.01, NLILabel.ENTAILMENT, source=f"s{i}", wid=f"w{i}", text=f"Strong support {i}.") for i in range(5)]
            + [_make_adv_obs(0.02, 0.96, 0.02, NLILabel.CONTRADICTION, source="dissent", wid="wd", text="Strong dissent.")],
        ),
        (
            "multiple_windows_same_source",
            pol_2src,
            [_make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="s1", sents=(i, i + 1), wid=f"w{i}", text=f"Win {i}.") for i in range(3)],
        ),
        (
            "exact_mirrored_sources_different_ids",
            pol_2src,
            [
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="mirror-a", wid="wa", text="Exact mirrored sentence."),
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="mirror-b", wid="wb", text="Exact mirrored sentence."),
            ],
        ),
        (
            "similar_non_identical_sources",
            pol_2src,
            [
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="news-a", wid="wa", text="The agency approved the bridge grant in 2024."),
                _make_adv_obs(0.95, 0.02, 0.03, NLILabel.ENTAILMENT, source="news-b", wid="wb", text="In 2024, the bridge grant was approved by the agency."),
            ],
        ),
        (
            "contradictory_independent_sources",
            pol_default,
            [
                _make_adv_obs(0.94, 0.03, 0.03, NLILabel.ENTAILMENT, source="src-a", wid="wa", text="Opened in 1932."),
                _make_adv_obs(0.03, 0.94, 0.03, NLILabel.CONTRADICTION, source="src-b", wid="wb", text="Opened in 1935."),
            ],
        ),
        (
            "compound_claim_partial_evidence",
            pol_default,
            [_make_adv_obs(0.92, 0.04, 0.04, NLILabel.ENTAILMENT, source="src-a", wid="wa", text="The bridge opened in 1932.")],
        ),
        (
            "neutral_windows_only",
            pol_default,
            [
                _make_adv_obs(0.45, 0.05, 0.50, NLILabel.NEUTRAL, source="src-a", wid="w1", text="Bridge is in California."),
                _make_adv_obs(0.40, 0.10, 0.50, NLILabel.NEUTRAL, source="src-b", wid="w2", text="Bridge spans a bay."),
            ],
        ),
    ]

    results = []
    for name, pol, obs_list in cases:
        out = aggregate_claim_verdict("Claim.", obs_list, policy=pol)
        results.append(
            {
                "scenario": name,
                "verdict": out.verdict.value,
                "reason_code": out.reason_code.value,
                "has_conflict": out.has_conflict,
                "independent_supporting_sources": out.independent_supporting_sources,
                "duplicates_collapsed": out.duplicates_collapsed,
            }
        )
    return results


def main() -> int:
    meta = load_json_file(PRED_META)
    actual_sha = _sha256_file(PRED_JSONL)
    if actual_sha != meta["predictions_sha256"]:
        raise SystemExit(
            f"Predictions checksum mismatch: {actual_sha} != {meta['predictions_sha256']}"
        )
    if meta["dataset"]["split"] != "calibration":
        raise SystemExit(f"Expected calibration split, got {meta['dataset']['split']!r}")

    grouped = _load_grouped_observations(PRED_JSONL)

    policies = [
        # Baseline & symmetric cutoffs (all verified against real aggregate_claim_verdict)
        PolicySpec("sym_0.50_conflict_any", 0.50, 0.50, None),
        PolicySpec("sym_0.60_conflict_any", 0.60, 0.60, None),
        PolicySpec("sym_0.70_conflict_any", 0.70, 0.70, None),
        PolicySpec("sym_0.80_conflict_any", 0.80, 0.80, None),
        # Asymmetric cutoffs (conflict: any)
        PolicySpec("asym_0.70e_0.60c_conflict_any", 0.70, 0.60, None),
        PolicySpec("asym_0.80e_0.60c_conflict_any", 0.80, 0.60, None),
        PolicySpec("asym_0.80e_0.70c_conflict_any", 0.80, 0.70, None),
        PolicySpec("asym_0.80e_0.75c_conflict_any", 0.80, 0.75, None),
        PolicySpec("asym_0.85e_0.75c_conflict_any", 0.85, 0.75, None),
        PolicySpec("asym_0.90e_0.80c_conflict_any", 0.90, 0.80, None),
        # Conflict threshold comparisons on baseline (0.50/0.50) and asymmetric (0.80/0.75)
        PolicySpec("sym_0.50_conflict_0.40", 0.50, 0.50, 0.40),
        PolicySpec("sym_0.50_conflict_0.50", 0.50, 0.50, 0.50),
        PolicySpec("sym_0.50_conflict_0.60", 0.50, 0.50, 0.60),
        PolicySpec("asym_0.80e_0.75c_conflict_0.40", 0.80, 0.75, 0.40),
        PolicySpec("asym_0.80e_0.75c_conflict_0.50", 0.80, 0.75, 0.50),
        PolicySpec("asym_0.80e_0.75c_conflict_0.60", 0.80, 0.75, 0.60),
    ]

    # Verify exact parity with production aggregate_claim_verdict() on all symmetric policies.
    for spec in policies:
        if spec.min_support_prob == spec.min_contra_prob and spec.min_conflict_prob is None:
            prod_pol = AggregationPolicy(
                min_decisive_probability=spec.min_support_prob,
                min_supporting_sources=spec.min_supporting_sources,
            )
            for eid, _cat, _gold, obs_list in grouped:
                real_out = aggregate_claim_verdict("Claim.", obs_list, policy=prod_pol)
                ref_v, ref_c = _eval_policy_on_obs("Claim.", obs_list, spec)
                if real_out.verdict is not ref_v or real_out.has_conflict != ref_c:
                    raise SystemExit(
                        f"PARITY MISMATCH on {spec.name} example={eid}: "
                        f"real=({real_out.verdict}, {real_out.has_conflict}) vs ref=({ref_v}, {ref_c})"
                    )

    policy_results = []
    for spec in policies:
        rows = []
        for _eid, cat, gold, obs_list in grouped:
            v, has_conf = _eval_policy_on_obs("Claim.", obs_list, spec)
            rows.append((cat, gold, v, has_conf))
        policy_results.append(
            {
                "name": spec.name,
                "params": {
                    "min_support_prob": spec.min_support_prob,
                    "min_contra_prob": spec.min_contra_prob,
                    "min_conflict_prob": spec.min_conflict_prob,
                    "min_supporting_sources": spec.min_supporting_sources,
                },
                "metrics": _compute_metrics(rows),
            }
        )

    adversarial = _run_adversarial_suite()
    report = {
        "schema_version": 1,
        "milestone": "M1.6.2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "epistemic_note": (
            "Synthetic AI-QC calibration split ONLY. NOT human-verified ground truth. "
            "Held-out test dataset was NOT accessed. Production aggregation policy unchanged."
        ),
        "predictions_artifact": {
            "file_name": PRED_JSONL.name,
            "sha256": actual_sha,
            "dataset_sha256": meta["dataset"]["sha256"],
            "example_count": len(grouped),
            "window_count": meta["window_count"],
        },
        "parity_verified_against_production_engine": True,
        "policies": policy_results,
        "adversarial_scenarios": adversarial,
    }
    write_json_atomic(OUT_REPORT, report)

    print(f"PARITY_VERIFIED: True (n={len(grouped)}, windows={meta['window_count']})")
    print(f"{'Policy':32s} {'Acc':>6s} {'MacF1':>6s} {'E_P':>6s} {'E_R':>6s} {'C_P':>6s} {'C_R':>6s} {'F_SUP':>6s} {'F_CON':>6s} {'Abst':>6s} {'Cov':>6s} {'Conf':>6s}")
    for pr in policy_results:
        m = pr["metrics"]
        ep = m["per_class"]["SUPPORTED"]
        cp = m["per_class"]["CONTRADICTED"]
        print(
            f"{pr['name']:32s} "
            f"{m['accuracy']:6.4f} {m['macro_f1']:6.4f} "
            f"{ep['precision']:6.4f} {ep['recall']:6.4f} "
            f"{cp['precision']:6.4f} {cp['recall']:6.4f} "
            f"{m['false_supported_rate']:6.4f} {m['false_contradicted_rate']:6.4f} "
            f"{m['abstention_rate']:6.4f} {m['coverage']:6.4f} {m['conflict_rate']:6.4f}"
        )
    print("\nADVERSARIAL SCENARIOS:")
    for adv in adversarial:
        print(f"  {adv['scenario']:42s} verdict={adv['verdict']:22s} reason={adv['reason_code']} conflict={adv['has_conflict']} indep={adv['independent_supporting_sources']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
