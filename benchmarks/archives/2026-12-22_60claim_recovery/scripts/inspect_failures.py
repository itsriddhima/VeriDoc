import json
from pathlib import Path

SCRATCH = Path(r"C:\Users\Riddhi\.gemini\antigravity\brain\a546156d-9742-4145-8b6d-1d4d09b0b4e9\scratch")
rows = json.loads((SCRATCH / "raw_results_canonical.json").read_text(encoding="utf-8"))

lines = []
for r in rows:
    resp = r["raw_response"]
    act = resp["overall_verdict"]
    exp = r["expected_verdict"]
    status = "PASS" if act == exp else "FAIL"
    lines.append(f"================================================================================")
    lines.append(f"[{status}] {r['id']} | cat={r['category']} | exp={exp} | act={act} | exp_page={r['expected_page']}")
    lines.append(f"CLAIM: {r['claim']}")
    for ci, c in enumerate(resp["claims"]):
        lines.append(f"  Sentence[{ci}]: {c['original_claim_text']!r} | is_decomposed={c['is_decomposed']} | lim={c['decomposition_limitation']!r} | comp_verdict={c['overall_verdict']}")
        for ac in c["atomic_claims"]:
            lines.append(f"    Atomic[{ac['claim_index']}]: {ac['claim_text']!r} -> {ac['verdict']} ({ac['reason_code']}) | conflict={ac['has_conflict']} | disagree={ac['has_disagreement']} | n_ev={len(ac['evidence_items'])}")
            # Show decisive windows or top 2 entailment and top 2 contradiction windows
            evs = ac["evidence_items"]
            decisive = [e for e in evs if e["decisive"]]
            top_ent = sorted(evs, key=lambda e: e["nli_scores"]["entailment"], reverse=True)[:2]
            top_con = sorted(evs, key=lambda e: e["nli_scores"]["contradiction"], reverse=True)[:2]
            shown = set()
            for tag, group in [("DECISIVE", decisive), ("TOP_ENT", top_ent), ("TOP_CON", top_con)]:
                for e in group:
                    key = (tag, e["window_id"])
                    if key in shown:
                        continue
                    shown.add(key)
                    pg = (e.get("locator") or {}).get("page_number")
                    sc = e["nli_scores"]
                    txt = e["text"].replace("\n", " ")[:180]
                    lines.append(
                        f"      [{tag}] pg={pg} ret={e['retrieval_score']:.3f} lbl={e['nli_label']} dec={e['decisive']} "
                        f"(E={sc['entailment']:.3f}, C={sc['contradiction']:.3f}, N={sc['neutral']:.3f}) | {txt!r}"
                    )

out = SCRATCH / "failures_dump.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {len(lines)} lines to {out}")
