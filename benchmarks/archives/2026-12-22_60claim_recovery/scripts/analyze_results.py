import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SCRATCH = Path(r"C:\Users\Riddhi\.gemini\antigravity\brain\a546156d-9742-4145-8b6d-1d4d09b0b4e9\scratch")
DATA_PATH = SCRATCH / "raw_results_canonical.json"

rows = json.loads(DATA_PATH.read_text(encoding="utf-8"))
CLASSES = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]


def percentile(sorted_vals, p):
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def compute_metrics(subset, name):
    n = len(subset)
    api_ok = [r for r in subset if r["http_status"] == 200 and r["raw_response"] is not None]
    api_fail = [r for r in subset if r["http_status"] != 200 or r["raw_response"] is None]

    # Confusion matrix: cm[expected][actual]
    cm = {e: {a: 0 for a in CLASSES} for e in CLASSES}
    for r in api_ok:
        exp = r["expected_verdict"]
        act = r["raw_response"]["overall_verdict"]
        cm[exp][act] += 1

    correct = sum(cm[c][c] for c in CLASSES)
    n_eval = len(api_ok)

    # Per-class precision, recall, F1
    class_metrics = {}
    f1s = []
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[e][c] for e in CLASSES if e != c)
        fn = sum(cm[c][a] for a in CLASSES if a != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        class_metrics[c] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "precision_num": tp, "precision_den": tp + fp,
            "recall": rec, "recall_num": tp, "recall_den": tp + fn,
            "f1": f1,
        }
    macro_f1 = sum(f1s) / len(CLASSES)

    # False SUPPORT rate: actual SUPPORTED among expected != SUPPORTED
    non_sup = sum(cm[e][a] for e in CLASSES if e != "SUPPORTED" for a in CLASSES)
    false_sup = sum(cm[e]["SUPPORTED"] for e in CLASSES if e != "SUPPORTED")

    # False CONTRADICTION rate: actual CONTRADICTED among expected != CONTRADICTED
    non_con = sum(cm[e][a] for e in CLASSES if e != "CONTRADICTED" for a in CLASSES)
    false_con = sum(cm[e]["CONTRADICTED"] for e in CLASSES if e != "CONTRADICTED")

    # Correct abstention rate: actual INSUFFICIENT_EVIDENCE among expected == INSUFFICIENT_EVIDENCE
    exp_insuf = sum(cm["INSUFFICIENT_EVIDENCE"].values())
    corr_abst = cm["INSUFFICIENT_EVIDENCE"]["INSUFFICIENT_EVIDENCE"]

    # Retrieval & evidence metrics
    # Check whether expected_page appears in retrieved evidence_items[*].locator.page_number
    # (for claims where expected_page is not None)
    claims_with_page = [r for r in api_ok if r["expected_page"] is not None]
    rel_retrieved = 0
    rel_failed = 0
    total_windows = 0
    irrelevant_windows_nli = 0  # windows from pages != expected_page (when expected_page is not None) or all windows for absent claims
    for r in api_ok:
        exp_page = r["expected_page"]
        pages_seen = set()
        for c in r["raw_response"]["claims"]:
            for ac in c["atomic_claims"]:
                for ev in ac["evidence_items"]:
                    total_windows += 1
                    pg = (ev.get("locator") or {}).get("page_number")
                    if pg is not None:
                        pages_seen.add(pg)
                    if exp_page is None or pg != exp_page:
                        irrelevant_windows_nli += 1
        if exp_page is not None:
            if exp_page in pages_seen:
                rel_retrieved += 1
            else:
                rel_failed += 1

    # Table/numerical accuracy
    num_claims = [r for r in api_ok if r["category"] == "numerical_table"]
    num_correct = sum(1 for r in num_claims if r["raw_response"]["overall_verdict"] == r["expected_verdict"])

    # Compound claim decomposition success rate
    # Check claims in compound_paraphrased (or any claim with >1 atomic claim)
    comp_claims = [r for r in api_ok if r["category"] == "compound_paraphrased"]
    comp_decomposed_ok = 0
    for r in comp_claims:
        c0 = r["raw_response"]["claims"][0]
        if c0["is_decomposed"] and c0["decomposition_limitation"] is None:
            comp_decomposed_ok += 1

    # Latencies (server total_ms and client_latency_ms)
    srv_lat = sorted(r["raw_response"]["stage_latency_ms"]["total_ms"] for r in api_ok)
    cli_lat = sorted(r["client_latency_ms"] for r in subset if r["client_latency_ms"] is not None)

    print(f"=== {name} (N={n}) ===")
    print(f"API success: {len(api_ok)}/{n} ({len(api_ok)/n*100:.1f}%), Exec fail: {len(api_fail)}/{n} ({len(api_fail)/n*100:.1f}%)")
    print(f"Accuracy: {correct}/{n_eval} ({correct/n_eval*100:.1f}%)")
    print("Confusion Matrix (rows=expected, cols=actual S/C/I):")
    for e in CLASSES:
        print(f"  {e:22s}: S={cm[e]['SUPPORTED']:2d}, C={cm[e]['CONTRADICTED']:2d}, I={cm[e]['INSUFFICIENT_EVIDENCE']:2d}")
    for c in CLASSES:
        m = class_metrics[c]
        print(f"  {c:22s}: P={m['precision_num']}/{m['precision_den']} ({m['precision']*100:.1f}%), R={m['recall_num']}/{m['recall_den']} ({m['recall']*100:.1f}%), F1={m['f1']*100:.1f}%")
    print(f"Macro-F1: {macro_f1*100:.1f}%")
    print(f"False SUPPORT rate: {false_sup}/{non_sup} ({false_sup/non_sup*100:.1f}%)")
    print(f"False CONTRADICTION rate: {false_con}/{non_con} ({false_con/non_con*100:.1f}%)")
    print(f"Correct abstention rate: {corr_abst}/{exp_insuf} ({corr_abst/exp_insuf*100:.1f}%)")
    print(f"Relevant page retrieval rate: {rel_retrieved}/{len(claims_with_page)} ({rel_retrieved/len(claims_with_page)*100:.1f}%)")
    print(f"Evidence retrieval failure rate: {rel_failed}/{len(claims_with_page)} ({rel_failed/len(claims_with_page)*100:.1f}%)")
    print(f"Irrelevant windows reaching NLI (page != expected_page or absent): {irrelevant_windows_nli}/{total_windows} ({irrelevant_windows_nli/total_windows*100:.1f}%)")
    print(f"Table/numerical accuracy: {num_correct}/{len(num_claims)} ({num_correct/len(num_claims)*100:.1f}%)")
    print(f"Compound decomposition success: {comp_decomposed_ok}/{len(comp_claims)} ({comp_decomposed_ok/len(comp_claims)*100:.1f}%)")
    print(f"Server latency ms: mean={sum(srv_lat)/len(srv_lat):.1f}, median={percentile(srv_lat, 0.5):.1f}, p95={percentile(srv_lat, 0.95):.1f}")
    print(f"Client latency ms: mean={sum(cli_lat)/len(cli_lat):.1f}, median={percentile(cli_lat, 0.5):.1f}, p95={percentile(cli_lat, 0.95):.1f}")
    print()


for doc_key, label in [("kestrel", "Kestrel Robotics Handbook"), ("vervemetrics", "VerveMetrics Annual Report"), ("synbio", "SynBio Research Paper")]:
    compute_metrics([r for r in rows if r["doc_key"] == doc_key], label)

compute_metrics(rows, "CONSOLIDATED (ALL 3 DOCUMENTS)")
