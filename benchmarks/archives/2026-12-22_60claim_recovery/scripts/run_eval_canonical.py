import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

SCRATCH = Path(r"C:\Users\Riddhi\.gemini\antigravity\brain\a546156d-9742-4145-8b6d-1d4d09b0b4e9\scratch")
CLAIMS_PATH = SCRATCH / "benchmark_claims.json"
OUT_PATH = SCRATCH / "raw_results_canonical.json"
API_URL = "http://127.0.0.1:8000/api/v1/verify"

claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
assert len(claims) == 60, f"Expected 60 claims, got {len(claims)}"

results = []
for idx, item in enumerate(claims, 1):
    canonical_doc_id = str(uuid.UUID(item["document_id"]))
    payload = {
        "response_text": item["claim"],
        "document_id": canonical_doc_id,
        "policy_profile": "experimental_m1_6",
    }
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    record = {
        "id": item["id"],
        "doc_key": item["doc_key"],
        "document_id": canonical_doc_id,
        "category": item["category"],
        "expected_verdict": item["expected_verdict"],
        "expected_page": item["page"],
        "claim": item["claim"],
        "source_passage": item["source_passage"],
        "http_status": None,
        "error": None,
        "client_latency_ms": None,
        "raw_response": None,
    }
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = resp.read().decode("utf-8")
            record["http_status"] = resp.status
            record["raw_response"] = json.loads(body)
    except urllib.error.HTTPError as exc:
        record["http_status"] = exc.code
        try:
            record["error"] = exc.read().decode("utf-8")
        except Exception:
            record["error"] = str(exc)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        record["client_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

    actual = (
        record["raw_response"]["overall_verdict"]
        if record["raw_response"]
        else f"ERROR({record['http_status']})"
    )
    print(f"[{idx:02d}/60] {item['id']} | exp={item['expected_verdict']} | act={actual} | {record['client_latency_ms']:.1f}ms")
    results.append(record)

OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print("Saved canonical raw results to", OUT_PATH)
