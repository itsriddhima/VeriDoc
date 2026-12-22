import json
from pathlib import Path

SCRATCH = Path(r"C:\Users\Riddhi\.gemini\antigravity\brain\a546156d-9742-4145-8b6d-1d4d09b0b4e9\scratch")
rows = json.loads((SCRATCH / "raw_results_canonical.json").read_text(encoding="utf-8"))

lines = []
for r in rows:
    resp = r["raw_response"]
    act = resp["overall_verdict"]
    exp = r["expected_verdict"]
    tag = "PASS" if act == exp else "FAIL"
    n_sent = len(resp["claims"])
    n_atom = sum(len(c["atomic_claims"]) for c in resp["claims"])
    lims = [bool(c["decomposition_limitation"]) for c in resp["claims"]]
    decomp = [c["is_decomposed"] for c in resp["claims"]]
    lines.append(f"[{tag}] {r['id']} ({r['category']}) exp={exp} act={act} exp_pg={r['expected_page']} | sents={n_sent} atoms={n_atom} decomp={decomp} lim={lims}")
    for ci, c in enumerate(resp["claims"]):
        for ac in c["atomic_claims"]:
            evs = ac["evidence_items"]
            max_e = max((e["nli_scores"]["entailment"] for e in evs), default=0.0)
            max_c = max((e["nli_scores"]["contradiction"] for e in evs), default=0.0)
            top_e_ev = max(evs, key=lambda e: e["nli_scores"]["entailment"], default=None)
            top_c_ev = max(evs, key=lambda e: e["nli_scores"]["contradiction"], default=None)
            lines.append(f"  S{ci}.A{ac['claim_index']}: {ac['claim_text']!r} -> {ac['verdict']} ({ac['reason_code']}) maxE={max_e:.3f} maxC={max_c:.3f}")
            if top_e_ev and max_e >= 0.4:
                pg = (top_e_ev.get("locator") or {}).get("page_number")
                lines.append(f"    bestE pg={pg} E={top_e_ev['nli_scores']['entailment']:.3f}: {top_e_ev['text'].replace(chr(10),' ')[:140]!r}")
            if top_c_ev and max_c >= 0.5:
                pg = (top_c_ev.get("locator") or {}).get("page_number")
                lines.append(f"    bestC pg={pg} C={top_c_ev['nli_scores']['contradiction']:.3f}: {top_c_ev['text'].replace(chr(10),' ')[:140]!r}")

out = SCRATCH / "all_60_compact.txt"
out.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {len(lines)} lines to {out}")
