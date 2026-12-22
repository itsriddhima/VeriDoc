"""Acquire, clean, and cache real permissively licensed documents for synthetic evaluation data.

Sources (strictly partitioned across ``calibration`` and ``held_out_test``):
1. Python Enhancement Proposals (``python/peps`` on GitHub) — ``CC0-1.0`` Public Domain.
2. US Federal Register Final Rules (``federalregister.gov`` API) — ``US-Public-Domain`` (17 U.S.C. 105).
3. English Wikipedia technical, scientific, medical, and infrastructure articles
   pinned to immutable ``oldid`` revision IDs — ``CC-BY-SA-4.0``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nli_eval_metrics import normalize_text_for_dedup  # noqa: E402
from synthetic_data_schema import (  # noqa: E402
    SourceDocumentRecord,
    SyntheticSchemaError,
    write_records_jsonl_atomic,
)


_USER_AGENT = (
    "VeriDoc-M1.3-SyntheticEvalFactory/1.0 "
    "(https://github.com/itsriddhima/VeriDoc; local non-commercial ML benchmark)"
)
_RST_ROLE_RE = re.compile(r":[a-zA-Z0-9_-]+:`([^`<]+?)(?:\s*<[^>]+>)?`")
_RST_LINK_RE = re.compile(r"`([^`<]+?)\s*<[^>]+>`_?_?")
_INLINE_MARKUP_RE = re.compile(r"``([^`]+)``|\*\*([^*]+)\*\*|\*([^*]+)\*")
_CITATION_BRACKET_RE = re.compile(r"\[\d+(?:,\s*\d+)*\]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_WIKI_STOP_SECTIONS = frozenset(
    {
        "see also",
        "references",
        "notes",
        "further reading",
        "external links",
        "bibliography",
        "sources",
    }
)


class SourceAcquisitionError(RuntimeError):
    """Raised when licensed source acquisition fails or violates split isolation."""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _http_get_with_retry(
    client: httpx.Client,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    max_attempts: int = 3,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                time.sleep(0.8 * attempt)
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                time.sleep(0.8 * attempt)
    raise SourceAcquisitionError(f"GET failed for {url!r} after {max_attempts} attempts: {last_exc}")


def clean_rst_prose(raw_rst: str, *, max_chars: int = 16000) -> str:
    """Strip PEP RFC-2822 headers, RST directives, tables, and code blocks into clean prose."""
    lines = raw_rst.splitlines()
    # Skip leading PEP header metadata block until first blank line after key: value lines.
    idx = 0
    if lines and ":" in lines[0]:
        while idx < len(lines) and lines[idx].strip():
            idx += 1
        while idx < len(lines) and not lines[idx].strip():
            idx += 1

    paragraphs: list[str] = []
    current: list[str] = []
    in_skip_block = False
    skip_indent = 0

    for line in lines[idx:]:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if in_skip_block:
            if not stripped:
                continue
            if indent > skip_indent:
                continue
            in_skip_block = False

        if not stripped:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue

        # Skip RST section underlines/overlines, tables, directives, footnotes, bullets with raw code
        if (
            len(stripped) >= 3
            and len(set(stripped)) == 1
            and stripped[0] in "=-~^\"'`+*#"
        ):
            current = []
            continue
        if stripped.startswith((".. ", ">>>", "| ", "+-", "===")):
            in_skip_block = True
            skip_indent = indent
            current = []
            continue
        if stripped.endswith("::") and len(stripped) < 80:
            in_skip_block = True
            skip_indent = indent
            if stripped != "::":
                cleaned_lead = stripped[:-2].strip()
                if cleaned_lead:
                    current.append(cleaned_lead + ".")
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        if indent >= 4 and not current:
            # Indented literal block
            continue

        text = _RST_ROLE_RE.sub(r"\1", stripped)
        text = _RST_LINK_RE.sub(r"\1", text)
        text = _INLINE_MARKUP_RE.sub(
            lambda m: m.group(1) or m.group(2) or m.group(3) or "", text
        )
        text = text.replace("[#", "[").replace("|", " ")
        text = _CITATION_BRACKET_RE.sub("", text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
        if text:
            current.append(text)

    if current:
        paragraphs.append(" ".join(current))

    kept = [
        p
        for p in paragraphs
        if len(p) >= 90 and any(ch.isalpha() for ch in p) and p.count(" ") >= 12
    ]
    joined = "\n\n".join(kept)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined)[:max_chars].strip()


def clean_federal_register_prose(
    raw_text: str,
    *,
    fallback_abstract: str = "",
    max_chars: int = 16000,
) -> str:
    """Clean wrapped plain-text US Federal Register rules into readable paragraphs."""
    source = raw_text if len(raw_text.strip()) >= 600 else fallback_abstract
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    raw_blocks = re.split(r"\n\s*\n", text)

    cleaned_blocks: list[str] = []
    for block in raw_blocks:
        flat = _MULTI_SPACE_RE.sub(" ", block.replace("\n", " ")).strip()
        if len(flat) < 100:
            continue
        upper = flat.upper()
        if any(
            marker in upper
            for marker in (
                "BILLING CODE",
                "FR DOC.",
                "LIST OF SUBJECTS IN",
                "SUPPLEMENTARY INFORMATION:",
                "FOR FURTHER INFORMATION CONTACT",
                "ADDRESSES:",
                "EFFECTIVE DATE:",
                "[[PAGE ",
            )
        ):
            continue
        if sum(ch.isalpha() for ch in flat) / max(len(flat), 1) < 0.65:
            continue
        cleaned_blocks.append(flat)
        if sum(len(x) for x in cleaned_blocks) >= max_chars:
            break

    if not cleaned_blocks and fallback_abstract.strip():
        cleaned_blocks.append(_MULTI_SPACE_RE.sub(" ", fallback_abstract).strip())

    joined = "\n\n".join(cleaned_blocks)
    return joined[:max_chars].strip()


def clean_wikipedia_prose(raw_extract: str, *, max_chars: int = 16000) -> str:
    """Strip MediaWiki section headers and trailing reference sections from plain-text extracts."""
    paragraphs: list[str] = []
    for raw_line in raw_extract.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("==") and line.endswith("=="):
            sec_title = line.strip("=").strip().casefold()
            if sec_title in _WIKI_STOP_SECTIONS:
                break
            continue
        cleaned = _CITATION_BRACKET_RE.sub("", line)
        cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
        if len(cleaned) >= 90 and cleaned.count(" ") >= 12:
            paragraphs.append(cleaned)
        if sum(len(p) for p in paragraphs) >= max_chars:
            break
    return "\n\n".join(paragraphs)[:max_chars].strip()


def _fetch_pep_document(
    client: httpx.Client,
    *,
    pep_num: str,
    split: str,
    commit_sha: str,
    retrieval_date_utc: str,
) -> SourceDocumentRecord:
    raw_text: str | None = None
    used_ext = "rst"
    for ext in ("rst", "txt"):
        url = f"https://raw.githubusercontent.com/python/peps/{commit_sha}/peps/pep-{pep_num}.{ext}"
        resp = client.get(url)
        if resp.status_code == 200:
            raw_text = resp.text
            used_ext = ext
            break
    if raw_text is None:
        raise SourceAcquisitionError(f"Could not locate PEP {pep_num} at commit {commit_sha}.")

    title_match = re.search(r"^Title:\s*(.+)$", raw_text, flags=re.MULTILINE)
    title = (
        f"PEP {int(pep_num)}: {title_match.group(1).strip()}"
        if title_match
        else f"PEP {int(pep_num)}"
    )
    prose = clean_rst_prose(raw_text)
    if len(prose) < 400:
        raise SourceAcquisitionError(f"PEP {pep_num} yielded insufficient prose ({len(prose)} chars).")

    canonical_url = f"https://raw.githubusercontent.com/python/peps/{commit_sha}/peps/pep-{pep_num}.{used_ext}"
    return SourceDocumentRecord(
        source_id=f"pep_{pep_num}",
        split=split,
        domain_family="python_pep_spec",
        source_title=title,
        source_url=canonical_url,
        source_revision=f"git:{commit_sha}",
        retrieval_date_utc=retrieval_date_utc,
        license="CC0-1.0",
        commercial_use_permitted=True,
        sha256=_sha256_text(prose),
        text=prose,
    )


def _fetch_federal_register_agency_docs(
    client: httpx.Client,
    *,
    agency_slug: str,
    target_count: int,
    split: str,
    claimed_doc_numbers: set[str],
    retrieval_date_utc: str,
) -> list[SourceDocumentRecord]:
    list_url = "https://www.federalregister.gov/api/v1/documents.json"
    resp = _http_get_with_retry(
        client,
        list_url,
        params={
            "conditions[agencies][]": agency_slug,
            "conditions[type][]": "RULE",
            "per_page": max(20, target_count * 3),
            "order": "newest",
        },
    )
    results = resp.json().get("results") or []
    collected: list[SourceDocumentRecord] = []

    for item in results:
        if len(collected) >= target_count:
            break
        doc_num = str(item.get("document_number") or "").strip()
        if not doc_num or doc_num in claimed_doc_numbers:
            continue
        det_resp = _http_get_with_retry(
            client,
            f"https://www.federalregister.gov/api/v1/documents/{doc_num}.json",
        )
        det = det_resp.json()
        raw_body = ""
        raw_text_url = det.get("raw_text_url")
        if isinstance(raw_text_url, str) and raw_text_url.startswith("https://"):
            try:
                raw_body = _http_get_with_retry(client, raw_text_url).text
            except SourceAcquisitionError:
                raw_body = ""
        abstract = str(det.get("abstract") or item.get("abstract") or "")
        prose = clean_federal_register_prose(raw_body, fallback_abstract=abstract)
        if len(prose) < 450:
            continue

        title = str(det.get("title") or item.get("title") or f"Federal Register {doc_num}").strip()
        html_url = str(
            det.get("html_url")
            or item.get("html_url")
            or f"https://www.federalregister.gov/d/{doc_num}"
        ).strip()
        pub_date = str(det.get("publication_date") or item.get("publication_date") or "unknown")

        claimed_doc_numbers.add(doc_num)
        collected.append(
            SourceDocumentRecord(
                source_id=f"fedreg_{agency_slug[:12].replace('-', '_')}_{doc_num.replace('-', '_')}",
                split=split,
                domain_family=f"us_federal_register:{agency_slug}",
                source_title=f"{title} (FR {doc_num})",
                source_url=html_url,
                source_revision=f"fr_doc:{doc_num}@pub:{pub_date}",
                retrieval_date_utc=retrieval_date_utc,
                license="US-Public-Domain (17 U.S.C. 105)",
                commercial_use_permitted=True,
                sha256=_sha256_text(prose),
                text=prose,
            )
        )

    if len(collected) < target_count:
        raise SourceAcquisitionError(
            f"Federal Register agency {agency_slug!r} yielded {len(collected)}/{target_count} usable documents."
        )
    return collected


def _fetch_wikipedia_article(
    client: httpx.Client,
    *,
    title_slug: str,
    split: str,
    retrieval_date_utc: str,
) -> SourceDocumentRecord:
    resp = _http_get_with_retry(
        client,
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "titles": title_slug,
            "prop": "extracts|revisions",
            "explaintext": "1",
            "rvprop": "ids|timestamp",
            "redirects": "1",
            "format": "json",
        },
    )
    pages = resp.json().get("query", {}).get("pages", {})
    if not pages:
        raise SourceAcquisitionError(f"Wikipedia returned empty pages for {title_slug!r}.")
    page = next(iter(pages.values()))
    if "missing" in page:
        raise SourceAcquisitionError(f"Wikipedia article missing: {title_slug!r}.")

    revs = page.get("revisions") or []
    if not revs:
        raise SourceAcquisitionError(f"Wikipedia article lacked revision metadata: {title_slug!r}.")
    revid = int(revs[0]["revid"])
    rev_ts = str(revs[0].get("timestamp") or retrieval_date_utc)
    title = str(page.get("title") or title_slug).strip()
    prose = clean_wikipedia_prose(str(page.get("extract") or ""))
    if len(prose) < 600:
        raise SourceAcquisitionError(
            f"Wikipedia article {title!r} yielded insufficient prose ({len(prose)} chars)."
        )

    safe_slug = re.sub(r"[^a-z0-9]+", "_", title_slug.casefold()).strip("_")
    return SourceDocumentRecord(
        source_id=f"wiki_{safe_slug}_{revid}",
        split=split,
        domain_family="wikipedia_encyclopedic",
        source_title=f"Wikipedia: {title}",
        source_url=f"https://en.wikipedia.org/w/index.php?oldid={revid}",
        source_revision=f"oldid:{revid}@{rev_ts}",
        retrieval_date_utc=retrieval_date_utc,
        license="CC-BY-SA-4.0",
        commercial_use_permitted=True,
        sha256=_sha256_text(prose),
        text=prose,
    )


def validate_source_corpus_isolation(documents: Sequence[SourceDocumentRecord]) -> None:
    """Verify source_id, source_url, source_title, and text SHA-256 disjointness across splits."""
    if not documents:
        raise SyntheticSchemaError("Source corpus cannot be empty.")

    seen_ids: set[str] = set()
    by_split: dict[str, list[SourceDocumentRecord]] = {"calibration": [], "held_out_test": []}
    for doc in documents:
        if doc.source_id in seen_ids:
            raise SyntheticSchemaError(f"Duplicate source_id in corpus: {doc.source_id!r}.")
        seen_ids.add(doc.source_id)
        if _sha256_text(doc.text) != doc.sha256:
            raise SyntheticSchemaError(f"SHA-256 mismatch on cached source {doc.source_id!r}.")
        by_split[doc.split].append(doc)

    if not by_split["calibration"] or not by_split["held_out_test"]:
        raise SyntheticSchemaError("Both splits must contain source documents.")

    for attr_name, fn in (
        ("source_url", lambda d: d.source_url),
        ("source_title", lambda d: normalize_text_for_dedup(d.source_title)),
        ("sha256", lambda d: d.sha256),
    ):
        overlap = sorted(
            {fn(d) for d in by_split["calibration"]}
            & {fn(d) for d in by_split["held_out_test"]}
        )
        if overlap:
            raise SyntheticSchemaError(
                f"Source corpus cross-split overlap on {attr_name}: {overlap[:5]}."
            )


def load_or_acquire_source_corpus(
    *,
    factory_config: Mapping[str, Any],
    cache_path: Path,
    max_workers: int = 4,
) -> list[SourceDocumentRecord]:
    """Idempotently load cached source corpus if valid, or acquire and verify from upstream."""
    if cache_path.is_file():
        cached_docs: list[SourceDocumentRecord] = []
        with cache_path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if line.strip():
                    cached_docs.append(SourceDocumentRecord(**json.loads(line)))
        expected_min = sum(
            len(grp["python_peps"])
            + len(grp["wikipedia_titles"])
            + sum(int(q["count"]) for q in grp["federal_register_agency_queries"])
            for grp in factory_config["source_groups"].values()
        )
        if len(cached_docs) == expected_min:
            validate_source_corpus_isolation(cached_docs)
            return cached_docs

    now_utc = datetime.now(timezone.utc).isoformat()
    limits = httpx.Limits(max_connections=max_workers + 2, max_keepalive_connections=max_workers)
    documents: list[SourceDocumentRecord] = []
    claimed_fr_docs: set[str] = set()

    with httpx.Client(
        headers={"User-Agent": _USER_AGENT},
        follow_redirects=True,
        timeout=25.0,
        limits=limits,
    ) as client:
        peps_head = _http_get_with_retry(
            client,
            "https://api.github.com/repos/python/peps/commits/main",
        ).json()
        peps_commit = str(peps_head["sha"]).strip()

        # 1. Sequential Federal Register agency rules (tracks claimed_fr_docs across splits).
        for split_name in ("calibration", "held_out_test"):
            grp = factory_config["source_groups"][split_name]
            for query in grp["federal_register_agency_queries"]:
                documents.extend(
                    _fetch_federal_register_agency_docs(
                        client,
                        agency_slug=str(query["agency"]),
                        target_count=int(query["count"]),
                        split=split_name,
                        claimed_doc_numbers=claimed_fr_docs,
                        retrieval_date_utc=now_utc,
                    )
                )

        # 2. Bounded-concurrency fetches for Python PEPs and Wikipedia articles.
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for split_name in ("calibration", "held_out_test"):
                grp = factory_config["source_groups"][split_name]
                for pep_num in grp["python_peps"]:
                    futures.append(
                        pool.submit(
                            _fetch_pep_document,
                            client,
                            pep_num=str(pep_num),
                            split=split_name,
                            commit_sha=peps_commit,
                            retrieval_date_utc=now_utc,
                        )
                    )
                for wiki_title in grp["wikipedia_titles"]:
                    futures.append(
                        pool.submit(
                            _fetch_wikipedia_article,
                            client,
                            title_slug=str(wiki_title),
                            split=split_name,
                            retrieval_date_utc=now_utc,
                        )
                    )
            for fut in as_completed(futures):
                documents.append(fut.result())

    documents.sort(key=lambda d: (d.split, d.source_id))
    validate_source_corpus_isolation(documents)
    write_records_jsonl_atomic(cache_path, [asdict(d) for d in documents])
    return documents
