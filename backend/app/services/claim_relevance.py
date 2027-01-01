"""Claim-specific evidence relevance gate placed between windowing and NLI.

Why this exists
---------------
Retrieval returns the *top-k nearest* passages whether or not any of them
actually discusses the claim, and window construction only slices them. NLI
models are trained on (premise, hypothesis) pairs that are assumed to be about
the same thing; fed an unrelated premise they routinely emit confident
``contradiction`` (or occasionally ``entailment``) labels. Embedding
similarity cannot filter these out: it only ranks, and it ranks "page header of
the same document" very high for every claim about that document.

What it does
------------
For every candidate window it decides, deterministically and with a recorded
reason, whether the window contains *the claim's own anchors*:

* content terms (stemmed, stop-words removed), with proper-noun / identifier
  terms weighted more than ordinary words;
* numeric tokens (normalised, so ``$1,840`` == ``1840`` and ``25.80`` ==
  ``25.8``).

Terms that appear in at least half of the candidate sentences for this claim
carry no discriminating information *in this candidate set* (typically the
company name that appears in every page header) and get zero weight. A window
is relevant only when it covers a majority of the claim's remaining weighted
anchors **and** at least two distinct anchors (or every anchor of a very short
claim). Retrieval similarity is recorded for provenance but is never evidence
of relevance on its own.

Contradictory evidence is deliberately retained: a contradiction shares the
claim's subject anchors and differs in a value, polarity or predicate, so one
mismatching anchor lowers coverage by at most its own weight and cannot, by
itself, push a window below the majority requirement.

Mixed-topic windows are *focused*: sentences of a relevant window that match
none of the claim's anchors are dropped before NLI so that an unrelated
neighbouring sentence can neither contradict nor entail the claim. Running
page headers/footers (``... Confidential ... Page 4``) are removed for the same
reason. Every decision (matched/missing terms, coverage, dropped sentences) is
returned so the caller can expose rejection reasons.

The module is pure (no I/O, no model calls). Any unexpected failure raises
``ClaimRelevanceError``; callers must treat it as an *execution error* and must
never silently fall back to unfiltered evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
import math
import re
from collections.abc import Sequence

from app.services.evidence_windowing import (
    EvidenceWindow,
    _compute_window_id,
    segment_sentences,
)


FOCUSED_WINDOW_STRATEGY = "window_2_focused"

# Structural constants (documented design choices, not tuned on any benchmark):
#   * a window must cover a *majority* of the claim's weighted anchors;
#   * a term present in at least half of the candidate sentences does not
#     discriminate between them (needs >= 6 sentences to be meaningful);
#   * at least two distinct anchors must match (one coincidental shared word,
#     such as a company name, is never enough).
MIN_ANCHOR_COVERAGE = 0.5
UBIQUITOUS_DOCUMENT_FREQUENCY = 0.5
MIN_SENTENCES_FOR_UBIQUITY = 6
MIN_MATCHED_ANCHORS = 2
ENTITY_WEIGHT = 2.0
WORD_WEIGHT = 1.0
NUMBER_WEIGHT = 1.0
# Kept equal to NUMBER_WEIGHT (1.0) so contradictory windows reporting a
# different financial value are not doubly penalized out of the relevance gate
# (preserving E2-C's contradiction-retention invariant). Issuer normalization
# (B1-A) resolves the imbalance where company names outweighed exact numbers.
FINANCIAL_NUMBER_WEIGHT = 1.0

_LEGAL_SUFFIX_STOPWORDS = frozenset(
    {
        "inc",
        "incorporated",
        "corp",
        "corporation",
        "co",
        "company",
        "ltd",
        "limited",
        "llc",
        "llp",
        "lp",
        "plc",
        "nv",
        "sa",
        "ag",
        "se",
        "holdings",
        "holding",
        "group",
    }
)


class ClaimRelevanceError(Exception):
    """Relevance could not be computed; this is an execution error, not a verdict."""


class RelevanceReason(StrEnum):
    RELEVANT = "RELEVANT"
    NO_ANCHOR_OVERLAP = "NO_ANCHOR_OVERLAP"
    LOW_ANCHOR_COVERAGE = "LOW_ANCHOR_COVERAGE"
    CLAIM_HAS_NO_ANCHORS = "CLAIM_HAS_NO_ANCHORS"
    PAGE_FURNITURE_ONLY = "PAGE_FURNITURE_ONLY"


_STOPWORDS = frozenset(
    """
    a an the and or but nor so yet of to in on at by for with from as into onto over under
    about above below between among through during before after since until within without
    is are was were be been being am do does did done has have had having will would shall
    should can could may might must it its this that these those their there then than
    they them he she his her we our you your i me my who whom whose which what when where
    why how all any each every both either neither some such no not only own same too very
    also just more most less least other another one two three four five six seven eight
    nine ten per via upon whether while although though because however therefore thus
    s t d ll re ve m
    """.split()
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.,][0-9]+)*")
_POSSESSIVE_RE = re.compile(r"(?<=[A-Za-z0-9])(?:'|’)s\b|(?<=s)(?:'|’)(?=\s|$|[.,;:!?])")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_PAGE_LINE_RE = re.compile(r"\bpage\s+\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE)
_TABLE_TAG_RE = re.compile(r"\[Table:[^\]]*\]", re.IGNORECASE)
_CELL_HEADER_PREFIX_RE = re.compile(r"^([^:]{1,80}:)\s*")
_INLINE_SECTION_HEADING_RE = re.compile(
    r"(?<=[.!?])\s+(?=\d{1,2}\.\d{1,2}\s+[A-Z])"
)
_NEGATION_OR_EXCEPTION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|cannot|except|exempt|ineligible|"
    r"prohibit\w*|without)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Term:
    key: str
    weight: float


def normalize_number(token: str) -> str | None:
    """Return a canonical numeric string, or ``None`` when ``token`` is not numeric."""
    if not _NUMBER_RE.fullmatch(token):
        return None
    cleaned = token.replace(",", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return format(value, ".10g")


def stem(word: str) -> str:
    """Very small deterministic suffix stripper (plural/tense insensitive)."""
    w = word.lower()
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("ing") and len(w) > 5:
        w = w[:-3]
    elif w.endswith("ed") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("es") and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    if w.endswith("e") and len(w) > 3:
        w = w[:-1]
    return w


def _strip_possessives(text: str) -> str:
    """Remove trailing possessive markers so entity-lookahead handles ``Datadog's``."""
    return _POSSESSIVE_RE.sub("", text)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(_strip_possessives(text))


def _number_weight(normalized_number: str) -> float:
    """Weight exact non-year financial quantities like entity anchors; keep years at 1.0."""
    if "." in normalized_number:
        return FINANCIAL_NUMBER_WEIGHT
    try:
        int_val = abs(int(normalized_number))
    except ValueError:
        return NUMBER_WEIGHT
    if 1900 <= int_val <= 2100:
        return NUMBER_WEIGHT
    if int_val >= 100:
        return FINANCIAL_NUMBER_WEIGHT
    return NUMBER_WEIGHT


def extract_issuer_terms(source_issuer: str) -> frozenset[str]:
    """Extract normalized discriminating name tokens from trusted issuer metadata.

    Generic legal-entity suffixes (``Inc.``, ``Corporation``, ``Holdings``, etc.)
    are excluded so they are never over-stripped from substantive claim text.
    """
    if not isinstance(source_issuer, str) or not source_issuer.strip():
        return frozenset()
    raw_terms = term_set(source_issuer)
    # Exclude terms corresponding to generic legal suffixes.
    suffix_stems = {stem(s) for s in _LEGAL_SUFFIX_STOPWORDS}
    return frozenset(
        t for t in raw_terms if t not in suffix_stems and not t.startswith("#")
    )


def _is_entity_like(raw: str, position: int, next_raw: str | None) -> bool:
    if any(ch.isdigit() for ch in raw) and any(ch.isalpha() for ch in raw):
        return True
    if len(raw) >= 2 and raw.isupper():
        return True
    if raw[:1].isupper():
        # A capitalised sentence-initial word is only an entity when followed
        # by another capitalised word ("Kestrel Robotics ...").
        if position > 0:
            return True
        return bool(next_raw and next_raw[:1].isupper())
    return False


def extract_terms(text: str) -> dict[str, float]:
    """Map anchor term -> weight for ``text`` (claim side)."""
    raw_tokens = _tokens(text)
    terms: dict[str, float] = {}
    for idx, raw in enumerate(raw_tokens):
        number = normalize_number(raw)
        if number is not None:
            terms[f"#{number}"] = max(
                terms.get(f"#{number}", 0.0), _number_weight(number)
            )
            continue
        lower = raw.lower()
        if lower in _STOPWORDS or len(lower) < 2:
            continue
        key = stem(lower)
        if not key:
            continue
        nxt = raw_tokens[idx + 1] if idx + 1 < len(raw_tokens) else None
        weight = ENTITY_WEIGHT if _is_entity_like(raw, idx, nxt) else WORD_WEIGHT
        terms[key] = max(terms.get(key, 0.0), weight)
    return terms


def term_set(text: str) -> set[str]:
    """Set of normalised term keys present in ``text`` (evidence side)."""
    found: set[str] = set()
    for raw in _tokens(text):
        number = normalize_number(raw)
        if number is not None:
            found.add(f"#{number}")
            continue
        lower = raw.lower()
        if lower in _STOPWORDS or len(lower) < 2:
            continue
        found.add(stem(lower))
    return found


def strip_page_furniture(text: str) -> tuple[str, bool]:
    """Remove running page headers/footers; return ``(clean_text, removed)``.

    A line ending in ``Page N`` / ``Page N of M`` is page furniture. When such a
    line sits within the first two lines of the text, the preceding line is the
    running title and is removed with it.
    """
    lines = text.split("\n")
    drop: set[int] = set()
    for i, line in enumerate(lines):
        if _PAGE_LINE_RE.search(line.strip()):
            drop.add(i)
            if i <= 1:
                drop.update(range(0, i))
    if not drop:
        return text, False
    kept = [line for i, line in enumerate(lines) if i not in drop]
    return "\n".join(kept).strip(), True


@dataclass(frozen=True)
class ClaimAnchors:
    claim_text: str
    terms: dict[str, float]


def build_claim_anchors(claim_text: str) -> ClaimAnchors:
    if not isinstance(claim_text, str) or not claim_text.strip():
        raise ClaimRelevanceError("claim_text must be a non-empty string.")
    return ClaimAnchors(claim_text=claim_text, terms=extract_terms(claim_text))


@dataclass(frozen=True)
class WindowRelevance:
    """Relevance decision for one candidate window, with full provenance."""

    window: EvidenceWindow
    relevant: bool
    reason: RelevanceReason
    matched_terms: tuple[str, ...]
    missing_terms: tuple[str, ...]
    coverage: float
    focused_window: EvidenceWindow | None = None
    dropped_sentence_indices: tuple[int, ...] = ()
    page_furniture_removed: bool = False

    @property
    def nli_window(self) -> EvidenceWindow:
        """The window that may be sent to NLI (only valid when ``relevant``)."""
        return self.focused_window if self.focused_window is not None else self.window


def _segments(window: EvidenceWindow, text: str) -> list[str] | None:
    """Re-segment a window into its original sentences when the mapping is exact."""
    try:
        parts = [p for p in segment_sentences(text)]
    except ValueError:
        return None
    if len(parts) != len(window.sentence_indices):
        return None
    return parts


def _split_focus_parts(text: str) -> list[str]:
    """Split text into sentences and separate inline numbered section headings."""
    try:
        base_parts = list(segment_sentences(text))
    except ValueError:
        base_parts = [text]
    parts: list[str] = []
    for part in base_parts:
        subparts = [p.strip() for p in _INLINE_SECTION_HEADING_RE.split(part) if p.strip()]
        if subparts:
            parts.extend(subparts)
    return parts


def _sentence_df(windows: Sequence[EvidenceWindow]) -> tuple[dict[str, int], int]:
    """Compute per-term sentence document frequency with table-caption deduplication.

    Ordinary prose pieces are counted once per unique sentence. For structured
    table-row pieces (containing ``|`` or ``[Table: ...]`` tags), repeated table
    caption tags, leading row-header prefixes, and repeated cell-header labels
    are counted at most once across the candidate set so structural boilerplate
    cannot artificially mark substantive claim anchors as ubiquitous.
    """
    unique_norms: list[str] = []
    seen: set[str] = set()
    for win in windows:
        # Compute document frequency on raw window text (including running page
        # headers/footers) so ubiquitous document-level terms such as the
        # company name or report year are properly down-weighted to zero.
        try:
            pieces = _split_focus_parts(win.text) if win.text.strip() else []
        except ValueError:
            pieces = []
        for piece in pieces or [win.text]:
            norm = " ".join(piece.split())
            if not norm or norm in seen:
                continue
            seen.add(norm)
            unique_norms.append(norm)

    # First pass: count how often table-level structural elements repeat.
    table_tag_counts: dict[str, int] = {}
    lead_prefix_counts: dict[str, int] = {}
    cell_header_counts: dict[str, int] = {}
    parsed_pieces: list[tuple[str, bool, list[str], str, list[str]]] = []

    for norm in unique_norms:
        tags = _TABLE_TAG_RE.findall(norm)
        for tag in set(tags):
            table_tag_counts[tag] = table_tag_counts.get(tag, 0) + 1
        without_tags = " ".join(_TABLE_TAG_RE.sub(" ", norm).split())
        is_table_row = "|" in without_tags
        lead_prefix = ""
        cells: list[str] = []
        if is_table_row:
            raw_cells = [c.strip() for c in without_tags.split("|")]
            first_cell = raw_cells[0] if raw_cells else ""
            # Check leading prefix up to and including the first ':' inside the first cell.
            colon_idx = first_cell.find(":")
            if colon_idx > 0:
                candidate_prefix = first_cell[: colon_idx + 1].strip()
                if candidate_prefix:
                    lead_prefix = candidate_prefix
                    lead_prefix_counts[lead_prefix] = (
                        lead_prefix_counts.get(lead_prefix, 0) + 1
                    )
            for cell in raw_cells[1:]:
                m = _CELL_HEADER_PREFIX_RE.match(cell)
                if m:
                    hdr = m.group(1).strip()
                    cell_header_counts[hdr] = cell_header_counts.get(hdr, 0) + 1
            cells = raw_cells
        parsed_pieces.append((without_tags, is_table_row, tags, lead_prefix, cells))

    repeated_tags = {t for t, c in table_tag_counts.items() if c >= 2}
    repeated_leads = {p for p, c in lead_prefix_counts.items() if c >= 2}
    repeated_cell_hdrs = {h for h, c in cell_header_counts.items() if c >= 2}

    df: dict[str, int] = {}
    counted_repeated_tags: set[str] = set()
    counted_repeated_leads: set[str] = set()
    counted_repeated_cell_hdrs: set[str] = set()

    for without_tags, is_table_row, tags, lead_prefix, cells in parsed_pieces:
        terms: set[str] = set()
        if not is_table_row and not tags:
            # Ordinary prose: unchanged document-frequency behavior.
            terms.update(term_set(without_tags))
        else:
            for tag in set(tags):
                if tag in repeated_tags:
                    if tag not in counted_repeated_tags:
                        counted_repeated_tags.add(tag)
                        terms.update(term_set(tag))
                else:
                    terms.update(term_set(tag))

            if is_table_row and cells:
                first_cell = cells[0]
                if lead_prefix and lead_prefix in repeated_leads:
                    if lead_prefix not in counted_repeated_leads:
                        counted_repeated_leads.add(lead_prefix)
                        terms.update(term_set(lead_prefix))
                    remainder = first_cell[len(lead_prefix) :].strip()
                    if remainder:
                        terms.update(term_set(remainder))
                else:
                    terms.update(term_set(first_cell))

                for cell in cells[1:]:
                    m = _CELL_HEADER_PREFIX_RE.match(cell)
                    if m:
                        hdr = m.group(1).strip()
                        if hdr in repeated_cell_hdrs:
                            if hdr not in counted_repeated_cell_hdrs:
                                counted_repeated_cell_hdrs.add(hdr)
                                terms.update(term_set(hdr))
                            remainder = cell[m.end() :].strip()
                            if remainder:
                                terms.update(term_set(remainder))
                            continue
                    terms.update(term_set(cell))
            else:
                terms.update(term_set(without_tags))

        for term in terms:
            df[term] = df.get(term, 0) + 1

    return df, len(unique_norms)


def _single_verified_source(windows: Sequence[EvidenceWindow]) -> bool:
    """Return True iff every candidate window originates from the same non-empty source."""
    if not windows:
        return False
    sources = {
        (win.source_type, win.source_id)
        for win in windows
        if win.source_type and win.source_id
    }
    if len(sources) != 1:
        return False
    return all(win.source_type and win.source_id for win in windows)


def assess_windows(
    claim_text: str,
    windows: Sequence[EvidenceWindow],
    *,
    source_issuer: str | None = None,
) -> list[WindowRelevance]:
    """Assess every window for relevance to ``claim_text`` (order preserved).

    When ``source_issuer`` is supplied from trusted metadata **and** every
    candidate window belongs to a single verified source, matching issuer name
    tokens are normalized out of the claim anchor weights (as long as at least
    one non-issuer anchor remains) so issuer repetition cannot dominate scoring.
    When source identity is missing, ambiguous, or spans multiple sources,
    issuer normalization is disabled to preserve cross-source discrimination.
    """
    anchors = build_claim_anchors(claim_text)
    try:
        return _assess(anchors, windows, source_issuer=source_issuer)
    except ClaimRelevanceError:
        raise
    except Exception as exc:  # fail closed: never fall back to unfiltered NLI input
        raise ClaimRelevanceError("Relevance computation failed.") from exc


def _assess(
    anchors: ClaimAnchors,
    windows: Sequence[EvidenceWindow],
    *,
    source_issuer: str | None = None,
) -> list[WindowRelevance]:
    if not windows:
        return []

    effective_terms = anchors.terms
    if source_issuer and _single_verified_source(windows):
        issuer_terms = extract_issuer_terms(source_issuer)
        if issuer_terms:
            non_issuer_terms = {
                t: w for t, w in anchors.terms.items() if t not in issuer_terms
            }
            if non_issuer_terms:
                effective_terms = non_issuer_terms

    df, n_sentences = _sentence_df(windows)
    ubiquitous: set[str] = set()
    if n_sentences >= MIN_SENTENCES_FOR_UBIQUITY:
        ubiquitous = {
            t for t, c in df.items() if c / n_sentences >= UBIQUITOUS_DOCUMENT_FREQUENCY
        }
        # Smooth IDF weighting down-weights document-common terms (such as a
        # fiscal year or entity name appearing in 20–45% of sentences) relative
        # to rare discriminating claim anchors without a hard frequency cliff.
        weights = {
            t: w * math.log((n_sentences + 1.0) / (df.get(t, 0) + 1.0))
            for t, w in effective_terms.items()
            if t not in ubiquitous
        }
    else:
        weights = {t: w for t, w in effective_terms.items() if t not in ubiquitous}
    total_weight = sum(weights.values())
    ordered_terms = tuple(sorted(weights))

    results: list[WindowRelevance] = []
    for win in windows:
        clean, furniture = strip_page_furniture(win.text)
        if not clean.strip():
            results.append(
                WindowRelevance(
                    window=win,
                    relevant=False,
                    reason=RelevanceReason.PAGE_FURNITURE_ONLY,
                    matched_terms=(),
                    missing_terms=ordered_terms,
                    coverage=0.0,
                    page_furniture_removed=True,
                )
            )
            continue

        if not weights or total_weight <= 0:
            results.append(
                WindowRelevance(
                    window=win,
                    relevant=False,
                    reason=RelevanceReason.CLAIM_HAS_NO_ANCHORS,
                    matched_terms=(),
                    missing_terms=(),
                    coverage=0.0,
                    page_furniture_removed=furniture,
                )
            )
            continue

        present = term_set(clean)
        matched = tuple(sorted(t for t in weights if t in present))
        missing = tuple(sorted(t for t in weights if t not in present))
        coverage = sum(weights[t] for t in matched) / total_weight
        # Allow 1 mismatching predicate/value anchor on 2-anchor claims so
        # contradictory evidence is retained; 3+ anchor claims require >= 2.
        required = min(MIN_MATCHED_ANCHORS, max(1, len(weights) - 1))

        if not matched:
            reason = RelevanceReason.NO_ANCHOR_OVERLAP
        elif coverage < MIN_ANCHOR_COVERAGE or len(matched) < required:
            reason = RelevanceReason.LOW_ANCHOR_COVERAGE
        else:
            reason = RelevanceReason.RELEVANT

        if reason is not RelevanceReason.RELEVANT:
            results.append(
                WindowRelevance(
                    window=win,
                    relevant=False,
                    reason=reason,
                    matched_terms=matched,
                    missing_terms=missing,
                    coverage=round(coverage, 4),
                    page_furniture_removed=furniture,
                )
            )
            continue

        focused, dropped = _focus_window(win, clean, weights, furniture)
        results.append(
            WindowRelevance(
                window=win,
                relevant=True,
                reason=RelevanceReason.RELEVANT,
                matched_terms=matched,
                missing_terms=missing,
                coverage=round(coverage, 4),
                focused_window=focused,
                dropped_sentence_indices=dropped,
                page_furniture_removed=furniture,
            )
        )
    return results


_MULTI_SPACE_COL_SPLIT_RE = re.compile(r" {2,}")
_NON_PIPE_COL_PREFIX_RE = re.compile(r"(?:^|\s)Col\d+\s*:\s*\S", re.IGNORECASE)
_TABLE_CELL_NUMERIC_RE = re.compile(
    r"^(?:[$€£¥]|US\$)?\s*\(?-?\d[\d,]*(?:\.\d+)?[%+]?\)?$|^[-–—]$"
)
_TABLE_CELL_PERIOD_RE = re.compile(
    r"^(?:FY\s?\d{2,4}|Q[1-4](?:\s+(?:19|20)\d{2})?|(?:19|20)\d{2})$",
    re.IGNORECASE,
)


def _is_multi_space_table_row(line: str) -> bool:
    """Conservatively detect a multi-space column-aligned table row."""
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return False
    if stripped.endswith((".", "!", "?", ";")):
        return False
    if not _MULTI_SPACE_COL_SPLIT_RE.search(stripped):
        return False
    cols = [c.strip() for c in _MULTI_SPACE_COL_SPLIT_RE.split(stripped) if c.strip()]
    if len(cols) < 2:
        return False
    value_cells = sum(
        1
        for cell in cols
        if _TABLE_CELL_NUMERIC_RE.fullmatch(cell) or _TABLE_CELL_PERIOD_RE.fullmatch(cell)
    )
    trailing_value_cells = sum(
        1
        for cell in cols[1:]
        if _TABLE_CELL_NUMERIC_RE.fullmatch(cell) or _TABLE_CELL_PERIOD_RE.fullmatch(cell)
    )
    if len(cols) >= 3:
        return value_cells >= 2 and trailing_value_cells >= 2
    # Two-column form: require a short non-sentence label and a compact numeric value cell.
    return (
        len(cols[0]) <= 60
        and not cols[0].endswith((".", "!", "?"))
        and bool(_TABLE_CELL_NUMERIC_RE.fullmatch(cols[1]))
        and cols[1] not in {"-", "–", "—"}
    )


def _is_table_row_text(text: str) -> bool:
    """Return True when ``text`` represents a structured table row."""
    without_tags_raw = _TABLE_TAG_RE.sub(" ", text).strip()
    if not without_tags_raw:
        return False
    without_tags_norm = " ".join(without_tags_raw.split())
    if "|" in without_tags_norm or "\t" in text:
        return True
    for line in without_tags_raw.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        if _NON_PIPE_COL_PREFIX_RE.search(line_s):
            return True
        if _is_multi_space_table_row(line_s):
            return True
    return False


def _join_kept_parts(kept_text: Sequence[str]) -> str:
    """Join retained focus parts, preserving newline boundaries around table rows."""
    cleaned = [part.strip() for part in kept_text if part and part.strip()]
    if not cleaned:
        return ""
    out = [cleaned[0]]
    for prev, curr in zip(cleaned, cleaned[1:]):
        sep = "\n" if (_is_table_row_text(prev) or _is_table_row_text(curr)) else " "
        out.append(sep)
        out.append(curr)
    return "".join(out)


def _focus_window(
    win: EvidenceWindow,
    clean_text: str,
    weights: dict[str, float],
    furniture_removed: bool,
) -> tuple[EvidenceWindow | None, tuple[int, ...]]:
    """Drop sentences of a relevant window that match none of the claim's anchors."""
    parts = _split_focus_parts(clean_text)
    exact_mapping = len(parts) == len(win.sentence_indices)
    kept_idx: list[int] = []
    kept_text: list[str] = []
    dropped: list[int] = []
    if len(parts) > 1:
        part_indices = win.sentence_indices if exact_mapping else tuple(range(len(parts)))
        part_matches = [
            {t for t in weights if t in term_set(part)}
            for part in parts
        ]
        for sent_index, part, matched in zip(part_indices, parts, part_matches):
            if not matched:
                dropped.append(sent_index)
                continue
            # Drop neighbouring sentences whose matched claim anchors are a strict
            # subset of another sentence in the same window (they add zero unique
            # claim anchors), unless the sentence carries a negation/exception cue.
            is_strict_subset = any(matched < other for other in part_matches)
            if is_strict_subset and not _NEGATION_OR_EXCEPTION_RE.search(part):
                dropped.append(sent_index)
                continue
            kept_idx.append(sent_index)
            kept_text.append(part.strip())

    if dropped and kept_idx:
        new_text = _join_kept_parts(kept_text)
        indices = tuple(kept_idx) if exact_mapping else win.sentence_indices
    elif furniture_removed and clean_text != win.text:
        new_text = clean_text
        indices = win.sentence_indices
        dropped = []
    else:
        return None, ()

    focused = replace(
        win,
        window_id=_compute_window_id(
            parent_evidence_id=win.parent_evidence_id,
            strategy=FOCUSED_WINDOW_STRATEGY,
            sentence_indices=indices,
            text=new_text,
        ),
        sentence_indices=indices,
        text=new_text,
        strategy=FOCUSED_WINDOW_STRATEGY,
    )
    return focused, tuple(dropped)
