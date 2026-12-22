import urllib.request
import json

ids = [
    "47b45bd02f904a4a840662268b7bff56",
    "12238f86cb334498bb8148434393d856",
    "1ca7628c09e741709b90e4b44928fd66",
]

for i in ids:
    url = f"http://127.0.0.1:8000/api/v1/documents/{i}"
    with urllib.request.urlopen(url) as resp:
        d = json.loads(resp.read().decode("utf-8"))
        print(
            f"id={i} | filename={d.get('filename')} | status={d.get('status')} "
            f"| page_count={d.get('page_count')} | indexed_chunk_count={d.get('indexed_chunk_count')} "
            f"| pages={len(d.get('pages', []))}"
        )
