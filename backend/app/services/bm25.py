"""Fast, dependency-free BM25Okapi lexical retriever for hybrid evidence search.

Complements dense semantic embeddings (Ollama ``nomic-embed-text``) by matching:
- exact numbers and currency/percentage values (normalised so ``$1,840`` == ``1840``)
- domain identifiers, model/gene codes, and acronyms (e.g. ``CascPET-4M-DS``, ``APBP``)
- rare proper nouns and stemmed content terms

Pure Python, zero external dependencies, deterministic, sub-millisecond on
single-document or small-collection chunk pools.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re

from app.services.claim_relevance import _STOPWORDS, normalize_number, stem


_IDENT_RE = re.compile(r"[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)+")
_WORD_NUM_RE = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text preserving identifiers, normalised numbers, and stems."""
    if not text:
        return []
    tokens: list[str] = []
    # Preserve compound identifiers such as CascPET-4M-DS or FY2025/2024 as whole tokens too.
    for match in _IDENT_RE.finditer(text):
        ident = match.group(0).lower()
        if any(ch.isalpha() for ch in ident) and any(ch.isdigit() for ch in ident):
            tokens.append(f"id:{ident}")
        elif "-" in ident or "_" in ident:
            tokens.append(f"id:{ident}")

    for raw in _WORD_NUM_RE.findall(text):
        num = normalize_number(raw)
        if num is not None:
            tokens.append(f"#{num}")
            continue
        lower = raw.lower()
        if lower in _STOPWORDS or len(lower) < 2:
            continue
        # Keep short uppercase acronyms (e.g. TPA, EHS, CFO, FY) unstemmed
        if len(raw) <= 5 and raw.isupper():
            tokens.append(lower)
        else:
            tokens.append(stem(lower))
    return tokens


class BM25Index:
    """In-memory BM25Okapi index over a sequence of document strings."""

    def __init__(
        self,
        documents: Sequence[str],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._doc_count = len(documents)
        self._doc_lens: list[int] = []
        self._tfs: list[Counter[str]] = []
        df: Counter[str] = Counter()

        for text in documents:
            toks = tokenize_for_bm25(text)
            tf = Counter(toks)
            self._tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        self._avgdl = (sum(self._doc_lens) / self._doc_count) if self._doc_count else 0.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        """Return BM25Okapi scores aligned with the indexed documents."""
        if self._doc_count == 0 or self._avgdl == 0.0:
            return [0.0] * self._doc_count
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return [0.0] * self._doc_count
        # Deduplicate repeated query terms gently via Counter weighting? Standard BM25 sums per occurrence.
        scores = [0.0] * self._doc_count
        k1 = self._k1
        b = self._b
        avgdl = self._avgdl
        for term in q_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, (tf, dl) in enumerate(zip(self._tfs, self._doc_lens)):
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                scores[idx] += idf * ((freq * (k1 + 1.0)) / denom)
        return scores

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        """Return up to ``k`` ``(doc_index, score)`` pairs with score > 0, descending."""
        if k <= 0 or self._doc_count == 0:
            return []
        scores = self.score_all(query)
        ranked = [(idx, sc) for idx, sc in enumerate(scores) if sc > 0.0]
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        return ranked[:k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Fuse multiple ordered ID rankings with Reciprocal Rank Fusion (RRF).

    Score(d) = sum_r w_r / (k + rank_r(d)), where rank_r is 1-based.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings.")
    scores: dict[str, float] = {}
    for r_idx, ranking in enumerate(rankings):
        w = weights[r_idx] if weights is not None else 1.0
        seen: set[str] = set()
        for rank, item_id in enumerate(ranking, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + w / (k + rank)
    return scores
