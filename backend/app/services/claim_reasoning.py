"""Deterministic reasoning that NLI models cannot do reliably.

NLI cross-encoders are poor at numerals, arithmetic and polarity: they will
happily label "$1.18/kg is lower than $1.04/kg" as *entailed* by a premise that
lists both numbers, or label a long unrelated sentence as contradicting a
claim. This module provides small, transparent, rule-based components that

* **guard entailment** (``entailment_guard``): an NLI ``entailment`` is only
  trusted when (a) every numeric quantity the claim asserts is present in the
  premise and (b) claim and premise agree in negation polarity. The guard can
  only *withhold* trust (turning a decisive support into an abstention); it
  never manufactures a verdict.
* **evaluate explicit arithmetic** (``evaluate_arithmetic_claim``): when the
  claim itself states a computable relation between quantities (a comparison
  such as "A is lower than B", a multiplier such as "more than 3.5 times", or
  a simple sum/difference equation), the relation is computed exactly and
  compared with the claim. The operands must be grounded in a single relevant
  evidence window; otherwise the component abstains.

Nothing here reads model scores. The functions are pure and deterministic.
Anything not recognised returns ``None`` (abstain) rather than guessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
import re
from collections.abc import Sequence

from app.schemas.verification import Verdict
from app.services.sentence_boundaries import find_sentence_boundaries


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90, "hundred": 100,
}

_SCALE_WORDS = {
    "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12,
    "bn": 1e9,
}
_SCALE_LETTERS = {"K": 1e3, "M": 1e6, "B": 1e9}

_QTY_RE = re.compile(
    r"(?<![A-Za-z0-9.])"
    r"(?P<cur>[$€£])?\s?"
    r"(?P<num>(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?)"
    r"(?:\s?(?P<scale>million|billion|thousand|trillion|bn)\b|(?P<sl>[KMB])\b)?"
    r"\s?(?P<pct>%|percent\b)?"
    r"(?P<unit>\s?°\s?[CFcf]|/\s?[A-Za-z]+)?",
    re.IGNORECASE,
)
_WORD_QTY_RE = re.compile(
    r"\b(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_YEAR_RE = re.compile(r"(?:19|20)\d{2}")
_MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\.?"
)
_DATE_RE = re.compile(
    rf"(?:"
    rf"\b(?:19|20)\d{{2}}[-/](?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12]\d|3[01])\b"
    rf"|\b(?:0?[1-9]|[12]\d|3[01])[-/](?:0?[1-9]|[12]\d|3[01])[-/](?:19|20)\d{{2}}\b"
    rf"|\b{_MONTH_PATTERN}\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?:\s*,\s*|\s+)(?:19|20)\d{{2}}\b"
    rf"|\b(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+{_MONTH_PATTERN}(?:\s*,\s*|\s+)(?:19|20)\d{{2}}\b"
    rf")",
    re.IGNORECASE,
)

_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|cannot|without|nobody|nothing|"
    r"[A-Za-z]+n't)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Quantity:
    value: float
    kind: str  # "$", "%", "degC"/"degF", "/unit" or "" (plain)
    scaled: bool
    start: int
    end: int
    decimals: int
    step: float  # smallest representable increment (rounding unit) of the stated value
    exact_value: Decimal | None = None
    exact_step: Decimal | None = None

    def is_year_like(self) -> bool:
        return (
            self.kind == ""
            and not self.scaled
            and self.value == int(self.value)
            and _YEAR_RE.fullmatch(str(int(self.value))) is not None
        )


def extract_quantities(text: str) -> list[Quantity]:
    """Extract numeric quantities (digits and small number words) from ``text``."""
    quantities: list[Quantity] = []
    for m in _QTY_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        scale = 1.0
        scaled = False
        if m.group("scale"):
            scale = _SCALE_WORDS[m.group("scale").lower()]
            scaled = True
        elif m.group("sl") and m.group("sl") in _SCALE_LETTERS:
            scale = _SCALE_LETTERS[m.group("sl")]
            scaled = True
        kind = ""
        if m.group("cur"):
            kind = "$"
        if m.group("pct"):
            kind = "%"
        unit = m.group("unit")
        if unit:
            u = unit.strip().replace(" ", "")
            if u.startswith("°"):
                kind = "deg" + u[1:].upper()
            elif not kind:
                kind = u.lower()
        decimals = len(raw.split(".", 1)[1]) if "." in raw else 0
        try:
            scale_dec = Decimal(int(scale))
            exact_value = Decimal(raw) * scale_dec
            exact_step = scale_dec * (Decimal(10) ** (-decimals))
        except InvalidOperation:
            exact_value = None
            exact_step = None
        quantities.append(
            Quantity(
                value=value * scale,
                kind=kind,
                scaled=scaled,
                start=m.start("num") if not m.group("cur") else m.start("cur"),
                end=m.end(),
                decimals=decimals,
                step=scale * 10.0 ** (-decimals),
                exact_value=exact_value,
                exact_step=exact_step,
            )
        )
    for m in _WORD_QTY_RE.finditer(text):
        word_val = _NUMBER_WORDS[m.group(1).lower()]
        quantities.append(
            Quantity(
                value=float(word_val),
                kind="",
                scaled=False,
                start=m.start(),
                end=m.end(),
                decimals=0,
                step=1.0,
                exact_value=Decimal(word_val),
                exact_step=Decimal(1),
            )
        )
    quantities.sort(key=lambda q: q.start)
    return quantities


def _decimal_value_and_step(q: Quantity) -> tuple[Decimal, Decimal]:
    if q.exact_value is not None and q.exact_step is not None:
        return q.exact_value, q.exact_step
    return Decimal(repr(q.value)), Decimal(repr(q.step))


def _values_rounding_equivalent(a: Quantity, b: Quantity) -> bool:
    """Return True when ``a`` and ``b`` match exactly or within rounding precision.

    Uses exact ``Decimal`` rounding intervals derived solely from each number's
    stated decimal precision and unit scale (no arbitrary global percentage
    tolerance). Applies rounding tolerance only when the two stated rounding
    units differ strictly (``coarse_step > fine_step``), checking the closed
    half-step interval ``|val_a - val_b| <= coarse_step / 2``.

    Intentionally separate from ``_values_match`` so ``entailment_guard``,
    ``ungrounded_quantities``, and ``evaluate_arithmetic_claim`` remain strict.
    """
    if _values_match(a, b):
        return True
    if a.kind and b.kind and a.kind != b.kind:
        return False

    va, sa = _decimal_value_and_step(a)
    vb, sb = _decimal_value_and_step(b)
    if (va < 0) != (vb < 0) and va != 0 and vb != 0:
        return False
    if va == 0 or vb == 0:
        return False

    candidates: list[tuple[Decimal, Decimal, Decimal, Decimal]] = []
    if a.scaled == b.scaled:
        candidates.append((va, sa, vb, sb))
    else:
        unscaled_val, unscaled_step = (va, sa) if not a.scaled else (vb, sb)
        scaled_val, scaled_step = (va, sa) if a.scaled else (vb, sb)
        if abs(unscaled_val) >= 100:
            for factor in (
                Decimal(10**3),
                Decimal(10**6),
                Decimal(10**9),
                Decimal(10**12),
            ):
                candidates.append(
                    (
                        scaled_val,
                        scaled_step,
                        unscaled_val * factor,
                        unscaled_step * factor,
                    )
                )

    for v1, s1, v2, s2 in candidates:
        if s1 == s2:
            continue
        coarse_step = s1 if s1 > s2 else s2
        if abs(v1 - v2) <= coarse_step / Decimal(2):
            return True
    return False


def _values_match(claim_q: Quantity, evidence_q: Quantity) -> bool:
    if claim_q.kind and evidence_q.kind and claim_q.kind != evidence_q.kind:
        return False
    a, b = claim_q.value, evidence_q.value
    if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        return True
    # Tables state "($ Millions)" once in the header: "412.7" grounds
    # "$412.7 million" when exactly one side carries an explicit scale word.
    if claim_q.scaled != evidence_q.scaled:
        small, large = (a, b) if claim_q.scaled is False else (b, a)
        for factor in (1e3, 1e6, 1e9, 1e12):
            if small != 0 and math.isclose(small * factor, large, rel_tol=1e-9):
                return True
    return False


def ungrounded_quantities(claim_text: str, premise_text: str) -> list[Quantity]:
    """Claim quantities that do not occur (with equal value) in the premise."""
    premise_qs = extract_quantities(premise_text)
    missing: list[Quantity] = []
    for cq in extract_quantities(claim_text):
        if not any(_values_match(cq, pq) for pq in premise_qs):
            missing.append(cq)
    return missing


def negation_count(text: str) -> int:
    return len(_NEGATION_RE.findall(text))


@dataclass(frozen=True)
class EntailmentGuardResult:
    trusted: bool
    reason_code: str | None = None
    detail: str | None = None


_DIRECTIONAL_CUE_RE = re.compile(
    r"(?P<up>\b(?:went\s+up|go(?:ne)?\s+up|increas(?:e[sd]?|ing)|rose|risen|ris(?:es?|ing)|"
    r"grew|grown|grow(?:s|ing)?|higher)\b)|"
    r"(?P<down>\b(?:went\s+down|go(?:ne)?\s+down|decreas(?:e[sd]?|ing)|fell|fallen|fall(?:s|ing)?|"
    r"declin(?:e[sd]?|ing)|lower)\b)",
    re.IGNORECASE,
)
_DIRECTIONAL_CONTEXT_RE = re.compile(
    r"\b(?:compared\s+(?:with|to)|year[\s-]+over[\s-]+year|yoy|versus|vs\.?|over\s+(?:the\s+)?prior\s+year)\b",
    re.IGNORECASE,
)
_LOCAL_NEGATION_BEFORE_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|[A-Za-z]+n't)\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)
_DIRECTIONAL_CLAUSE_CONJ_RE = re.compile(
    r"\b(?:while|whereas|although|though|however|but|yet|and)\b",
    re.IGNORECASE,
)
_LEADING_TIME_CLAUSE_RE = re.compile(
    r"^(?:during|in|for|as\s+of|over|across)\s+[^,]+,\s*",
    re.IGNORECASE,
)
_POSSESSIVE_ENTITY_PREFIX_RE = re.compile(
    r"^.+?(?:'s|s'|’s|s’)\s+",
)
_TRAILING_COPULA_RE = re.compile(
    r"\s+\b(?:was|were|is|are|became|been|have|has|had|also|slightly|modestly|significantly|substantially)\b$",
    re.IGNORECASE,
)
_METRIC_TO_CUE_GAP_RE = re.compile(
    r"^(?:'s|’s)?\s*(?:(?:was|were|is|are|has|have|had|been|became|also|further|"
    r"slightly|modestly|sharply|significantly|substantially|steadily|rapidly|"
    r"dramatically|marginally|notably|materially|reportedly|continu(?:e|ed|es|ing)|to)\s+)*$",
    re.IGNORECASE,
)
_CUE_TO_METRIC_GAP_RE = re.compile(
    r"^\s+(?:in|of|for)\s+(?:(?:the|our|its|their|total|annual)\s+)?$",
    re.IGNORECASE,
)
_UNCHANGED_CUE_RE = re.compile(
    r"\b(?:(?:remained?|stay(?:ed)?|was|were)\s+(?:unchanged|flat)|unchanged)\b",
    re.IGNORECASE,
)
_COMPARISON_CONN_RE = re.compile(
    r"\b(?:compared\s+(?:with|to)|versus|vs\.?)\b",
    re.IGNORECASE,
)
_FROM_TO_YEARS_RE = re.compile(
    r"\bfrom\s+(?:FY\s?)?((?:19|20)\d{2})\s+to\s+(?:FY\s?)?((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_NON_METRIC_SUBJECTS = frozenset({
    "it", "they", "this", "that", "these", "those",
    "we", "company", "firm", "issuer", "amount", "figure", "number", "metric", "total",
})


@dataclass(frozen=True)
class _DirectionalClaim:
    metric: str
    direction: str  # "increase" | "decrease"
    negated: bool = False
    periods: tuple[int, int] | None = None  # ordered (primary_year, comparison_year)


def _directional_cue_direction(match: re.Match[str]) -> str:
    return "increase" if match.group("up") is not None else "decrease"


def _ordered_reporting_years(text: str) -> list[int]:
    """Return reporting years in appearance order (reusing existing year-span logic)."""
    return [year for _, _, year in _iter_reporting_year_spans(text)]


def _extract_ordered_comparison_periods(text: str) -> tuple[int, int] | None:
    """Extract an ordered ``(primary_year, comparison_year)`` pair if unambiguous."""
    comp = _COMPARISON_CONN_RE.search(text)
    if comp is not None:
        left_years = list(dict.fromkeys(_ordered_reporting_years(text[:comp.start()])))
        right_years = list(dict.fromkeys(_ordered_reporting_years(text[comp.end():])))
        if len(left_years) == 1 and len(right_years) == 1 and left_years[0] != right_years[0]:
            return (left_years[0], right_years[0])
        return None
    ft = _FROM_TO_YEARS_RE.search(text)
    if ft is not None:
        y_start, y_end = int(ft.group(1)), int(ft.group(2))
        if y_start != y_end:
            return (y_end, y_start)
    return None


def _extract_directional_claim(claim_text: str) -> _DirectionalClaim | None:
    """Conservatively identify a period-over-period directional claim with polarity and periods."""
    years = _extract_reporting_years(claim_text)
    has_context = (
        _DIRECTIONAL_CONTEXT_RE.search(claim_text) is not None
        or len(years) >= 2
    )
    if not has_context:
        return None
    matches = list(_DIRECTIONAL_CUE_RE.finditer(claim_text))
    if len(matches) != 1:
        return None
    m = matches[0]
    raw_before = claim_text[:m.start()]
    negated = _LOCAL_NEGATION_BEFORE_RE.search(raw_before) is not None
    if negated:
        raw_before = _LOCAL_NEGATION_BEFORE_RE.sub("", raw_before)
        raw_before = re.sub(
            r"\s+\b(?:did|does|do|has|have|had|was|were|is|are)\b\s*$",
            "",
            raw_before,
            flags=re.IGNORECASE,
        )
    before = raw_before.strip()
    before = _LEADING_TIME_CLAUSE_RE.sub("", before).strip()
    if "," in before:
        before = before.rsplit(",", 1)[-1].strip()
    before = _POSSESSIVE_ENTITY_PREFIX_RE.sub("", before).strip()
    while True:
        stripped = _TRAILING_COPULA_RE.sub("", before).strip()
        if stripped == before:
            break
        before = stripped
    metric = _canonicalize_metric_label(before)
    if not _is_valid_metric_label(metric) or metric in _NON_METRIC_SUBJECTS:
        return None
    periods = _extract_ordered_comparison_periods(claim_text)
    if len(years) >= 2 and periods is None:
        # Claim mentions multiple years but comparison order is ambiguous.
        return None
    return _DirectionalClaim(
        metric=metric,
        direction=_directional_cue_direction(m),
        negated=negated,
        periods=periods,
    )


def _split_directional_comparative_segments(sentence: str) -> list[str]:
    """Split a sentence on clause/conjunction boundaries while keeping ``compared with/to`` intact."""
    date_spans = _date_spans(sentence)
    parts: list[str] = []
    start = 0
    for m in re.finditer(r";|,\s+", sentence):
        if any(d_start < m.end() and m.start() < d_end for d_start, d_end in date_spans):
            continue
        parts.append(sentence[start:m.start()])
        start = m.end()
    parts.append(sentence[start:])
    segments: list[str] = []
    for part in parts:
        for sub in _DIRECTIONAL_CLAUSE_CONJ_RE.split(part):
            cleaned = sub.strip()
            if cleaned:
                segments.append(cleaned)
    return segments


def _cue_matches_claim_polarity(
    cue_kind: str,  # "increase" | "decrease" | "unchanged"
    cue_negated: bool,
    claim: _DirectionalClaim,
) -> bool:
    if not claim.negated:
        return (not cue_negated) and cue_kind == claim.direction
    # Negated directional claim:
    #   "did not increase" is supported by: "did not increase", "decreased", "remained unchanged".
    #   "did not decrease" is supported by: "did not decrease", "increased", "remained unchanged".
    if cue_kind == claim.direction and cue_negated:
        return True
    opposite = "decrease" if claim.direction == "increase" else "increase"
    if cue_kind == opposite and not cue_negated:
        return True
    if cue_kind == "unchanged" and not cue_negated:
        return True
    return False


def _premise_has_directional_support(
    premise_text: str,
    directional_claim: _DirectionalClaim,
) -> bool:
    """True when one premise comparative segment links compatible direction, polarity, and periods to the metric."""
    tokens = directional_claim.metric.split()
    if not tokens:
        return False
    metric_re = re.compile(
        r"\b" + r"[\s-]+".join(re.escape(tok) for tok in tokens) + r"\b",
        re.IGNORECASE,
    )
    for sent in _split_sentences(premise_text):
        for seg in _split_directional_comparative_segments(sent):
            metric_matches = list(metric_re.finditer(seg))
            if not metric_matches:
                continue
            if directional_claim.periods is not None:
                seg_periods = _extract_ordered_comparison_periods(seg)
                if seg_periods != directional_claim.periods:
                    continue
            cues: list[tuple[re.Match[str], str]] = [
                (m, _directional_cue_direction(m))
                for m in _DIRECTIONAL_CUE_RE.finditer(seg)
            ]
            if directional_claim.negated:
                cues.extend(
                    (m, "unchanged") for m in _UNCHANGED_CUE_RE.finditer(seg)
                )
            for cue, cue_kind in cues:
                cue_negated = (
                    _LOCAL_NEGATION_BEFORE_RE.search(seg[:cue.start()]) is not None
                )
                if not _cue_matches_claim_polarity(
                    cue_kind, cue_negated, directional_claim
                ):
                    continue
                for mm in metric_matches:
                    if mm.end() <= cue.start():
                        gap = seg[mm.end():cue.start()]
                        if cue_negated:
                            gap = _LOCAL_NEGATION_BEFORE_RE.sub(" ", gap)
                            gap = re.sub(
                                r"\b(?:did|does|do)\b",
                                " ",
                                gap,
                                flags=re.IGNORECASE,
                            )
                        if _METRIC_TO_CUE_GAP_RE.match(gap):
                            return True
                    elif cue.end() <= mm.start():
                        if _CUE_TO_METRIC_GAP_RE.match(seg[cue.end():mm.start()]):
                            return True
    return False


def entailment_guard(claim_text: str, premise_text: str) -> EntailmentGuardResult:
    """Decide whether an NLI ``entailment`` for this pair may be trusted."""
    missing = ungrounded_quantities(claim_text, premise_text)
    if missing:
        shown = ", ".join(_format_value(q) for q in missing[:5])
        return EntailmentGuardResult(
            False,
            "NUMERIC_QUANTITY_NOT_IN_EVIDENCE",
            f"Claim quantity not present in the evidence window: {shown}.",
        )
    directional_claim = _extract_directional_claim(claim_text)
    if directional_claim is not None and directional_claim.negated:
        if not _premise_has_directional_support(premise_text, directional_claim):
            return EntailmentGuardResult(
                False,
                "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE",
                (
                    f"Negated directional {directional_claim.direction} claim for "
                    f"'{directional_claim.metric}' lacks compatible metric-scoped "
                    "directional evidence."
                ),
            )
        return EntailmentGuardResult(True)
    if (negation_count(claim_text) % 2) != (negation_count(premise_text) % 2):
        return EntailmentGuardResult(
            False,
            "NEGATION_POLARITY_MISMATCH",
            "Claim and evidence disagree in negation polarity; "
            "entailment is not trusted.",
        )
    if directional_claim is not None and not _premise_has_directional_support(
        premise_text, directional_claim
    ):
        return EntailmentGuardResult(
            False,
            "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE",
            (
                f"Directional {directional_claim.direction} claim for "
                f"'{directional_claim.metric}' lacks matching metric-scoped "
                "directional evidence."
            ),
        )
    return EntailmentGuardResult(True)


def _format_value(q: Quantity) -> str:
    return f"{q.value:g}{q.kind if q.kind in ('%',) else ''}"


# ---------------------------------------------------------------------------
# Contradiction trust guard
# ---------------------------------------------------------------------------

_YEAR_WORD_RE = re.compile(
    r"(?<![$,.\d])(?:FY\s?)?((?:19|20)\d{2})(?![\d]|\.\d|,\d)",
    re.IGNORECASE,
)
_AGGREGATE_CUE_RE = re.compile(
    r"\b(?:total|totaled|totalled|totaling|totalling|combined|aggregate|overall|sum(?:\s+of)?)\b",
    re.IGNORECASE,
)
_COMPARATIVE_THRESHOLD_RE = re.compile(
    r"\b(?:more than|greater than|higher than|larger than|bigger than|"
    r"less than|fewer than|lower than|smaller than|"
    r"at least|at most|exceeds?|over|under|above|below)\b",
    re.IGNORECASE,
)
_KV_METRIC_RE = re.compile(
    r"(?P<metric>[A-Za-z][A-Za-z0-9\s/&()'-]{0,60}?)\s*"
    r"(?:=|:|\b(?:was|were|is|are|of|totaled|totalled|reported|at|equals?)\b)\s*"
    r"(?P<val>[$€£]?\s?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:million|billion|thousand|trillion|bn)\b|[KMB]\b)?"
    r"\s?(?:%|percent\b)?)",
    re.IGNORECASE,
)
_VAL_OF_METRIC_RE = re.compile(
    r"(?P<val>[$€£]?\s?\d[\d,]*(?:\.\d+)?"
    r"(?:\s?(?:million|billion|thousand|trillion|bn)\b|[KMB]\b)?"
    r"\s?(?:%|percent\b)?)"
    r"\s+(?:of|in|for)\s+"
    r"(?P<metric>[A-Za-z][A-Za-z0-9\s/&'-]{0,50}?)(?=[,;:.?!]|\band\b|\bwith\b|\bas\b|$)",
    re.IGNORECASE,
)
_MONTH_YEAR_RE = re.compile(
    rf"\b{_MONTH_PATTERN}\s+(?:19|20)\d{{2}}\b",
    re.IGNORECASE,
)
_TERM_EXPIRATION_RE = re.compile(
    rf"\b(?:through|until|expir(?:es?|ed|ing)(?:\s+on)?|matur(?:es?|ed|ing)(?:\s+on)?|"
    rf"extended\s+(?:its|the)\s+(?:\w+\s+){{0,4}}?term(?:\s+of\s+[^,;.]{{1,60}}?)?\s+to)\s+"
    rf"(?P<exp_date>{_DATE_RE.pattern}|{_MONTH_YEAR_RE.pattern})",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r";|,\s+|\bcompared\s+(?:with|to)\b", re.IGNORECASE)
_COMPARISON_SPLIT_RE = re.compile(r"\bcompared\s+(?:with|to)\b", re.IGNORECASE)
_PIPE_HEADER_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")
_COL_PREFIX_RE = re.compile(r"^Col\d+\s*:\s*", re.IGNORECASE)
_METRIC_STOPWORDS = frozenset({
    "the", "a", "an", "in", "for", "and", "or", "by", "on", "at",
    "its", "our", "their", "company", "companys", "as", "with",
})
_LEADING_OR_TRAILING_MODIFIERS = frozenset({"non-gaap", "gaap"})
_TRAILING_YEAR_TOKEN_RE = re.compile(r"^(?:fy)?(?:19|20)\d{2}$", re.IGNORECASE)
_NON_GAAP_PHRASE_RE = re.compile(r"\bnon[\s-]+gaap\b", re.IGNORECASE)
_NON_METRIC_PERIOD_LABELS = frozenset({"fiscal", "fiscal year", "year", "years", "quarter", "period"})
_LEADING_REPORTING_VERB_RE = re.compile(
    r"^.+?\b(?:did\s+not\s+report|reported|generated|recorded|posted|achieved|incurred|spent|paid|earned|disclosed)\s+"
    r"(?!(?:in|for|on|during|to|by|from|under|as|of|at|with)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContradictionGuardResult:
    trusted: bool
    reason_code: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class _MetricValue:
    metric: str
    quantity: Quantity
    years: frozenset[int] = frozenset()
    date: str | None = None
    expiration_date: str | None = None


def _iter_reporting_year_spans(text: str) -> list[tuple[int, int, int]]:
    """Return ``(start, end, year)`` spans for reporting years, including compact dates."""
    matches: list[tuple[int, int, int]] = []
    for m in _YEAR_WORD_RE.finditer(text):
        s, e = m.span()
        try:
            matches.append((s, e, int(m.group(1))))
        except ValueError:
            continue
    for dm in _DATE_RE.finditer(text):
        for ym in _YEAR_RE.finditer(dm.group(0)):
            s, e = dm.start() + ym.start(), dm.start() + ym.end()
            if any(s < ms_e and ms_s < e for ms_s, ms_e, _ in matches):
                continue
            matches.append((s, e, int(ym.group(0))))
    matches.sort(key=lambda item: item[0])
    return matches


def _extract_reporting_years(text: str) -> frozenset[int]:
    """Extract 4-digit reporting years (e.g. 2025, FY2025, July 25, 2026, Feb 28,2026)."""
    return frozenset(year for _, _, year in _iter_reporting_year_spans(text))


def _term_expiration_spans(text: str) -> list[tuple[int, int, str]]:
    """Return ``(start, end, date_text)`` spans for explicit term-expiration dates."""
    return [
        (m.start("exp_date"), m.end("exp_date"), m.group("exp_date").strip())
        for m in _TERM_EXPIRATION_RE.finditer(text)
    ]


def _term_expiration_full_spans(text: str) -> list[tuple[int, int, int, int, str]]:
    """Return ``(cue_start, cue_end, date_start, date_end, date_text)`` for expirations."""
    return [
        (
            m.start(),
            m.end(),
            m.start("exp_date"),
            m.end("exp_date"),
            m.group("exp_date").strip(),
        )
        for m in _TERM_EXPIRATION_RE.finditer(text)
    ]


def _all_date_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans for full calendar dates and month-year expressions."""
    spans: list[tuple[int, int]] = []
    for regex in (_DATE_RE, _MONTH_YEAR_RE):
        for m in regex.finditer(text):
            s, e = m.span()
            if any(s < sp_e and sp_s < e for sp_s, sp_e in spans):
                continue
            spans.append((s, e))
    spans.sort(key=lambda sp: sp[0])
    return spans


def _strip_expiration_and_date_from_metric(
    seg: str,
    metric_start: int,
    metric_end: int,
    exp_full_spans: Sequence[tuple[int, int, int, int, str]],
    date_spans: Sequence[tuple[int, int]],
) -> tuple[str, int]:
    """Trim expiration cues and date expressions from a candidate metric span.

    Returns ``(raw_metric_text, effective_metric_end)``. Returns ``("", metric_start)``
    when the candidate metric consists solely of an expiration cue or date expression.
    """
    m_start, m_end = metric_start, metric_end
    for cue_start, cue_end, _, _, _ in exp_full_spans:
        if cue_start < m_end and m_start < cue_end:
            if cue_start <= m_start:
                m_start = max(m_start, cue_end)
            else:
                m_end = min(m_end, cue_start)
    for d_start, d_end in date_spans:
        if d_start < m_end and m_start < d_end:
            if d_start <= m_start:
                m_start = max(m_start, d_end)
            else:
                m_end = min(m_end, d_start)
    if m_start >= m_end:
        return "", m_start
    return seg[m_start:m_end], m_end


def _extract_explicit_dates(
    text: str,
    *,
    exclude_spans: Sequence[tuple[int, int]] = (),
) -> list[str]:
    """Extract full calendar dates and month-year dates outside ``exclude_spans``."""
    found: list[tuple[int, int, str]] = []
    for regex in (_DATE_RE, _MONTH_YEAR_RE):
        for m in regex.finditer(text):
            s, e = m.span()
            if any(s < ex_e and ex_s < e for ex_s, ex_e in exclude_spans):
                continue
            if any(s < f_e and f_s < e for f_s, f_e, _ in found):
                continue
            found.append((s, e, m.group(0).strip()))
    found.sort(key=lambda item: item[0])
    return [item[2] for item in found]


def _extract_non_expiration_years(
    text: str,
    expiration_spans: Sequence[tuple[int, int]],
) -> frozenset[int]:
    """Extract reporting years that do not belong to term-expiration dates."""
    years: set[int] = set()
    for s, e, year in _iter_reporting_year_spans(text):
        if any(s < ex_e and ex_s < e for ex_s, ex_e in expiration_spans):
            continue
        years.add(year)
    return frozenset(years)


def _normalize_spans(
    spans: Sequence[tuple[int, int]] | Sequence[tuple[int, int, str]],
) -> list[tuple[int, int]]:
    return [(sp[0], sp[1]) for sp in spans]


def _split_sentences(line: str) -> list[str]:
    """Split a non-table line into independent sentences using shared boundaries."""
    boundaries = find_sentence_boundaries(line)
    if not boundaries:
        return [line]
    sentences: list[str] = []
    start = 0
    for sent_end, next_start in boundaries:
        sent = line[start:sent_end].strip()
        if sent:
            sentences.append(sent)
        start = next_start
    tail = line[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or [line]


def _split_clauses_preserving_dates(sentence: str) -> list[str]:
    """Split a sentence on ``;`` or ``, `` without cutting inside calendar dates."""
    date_spans = _date_spans(sentence)
    parts: list[str] = []
    start = 0
    for m in _CLAUSE_SPLIT_RE.finditer(sentence):
        if any(d_start < m.end() and m.start() < d_end for d_start, d_end in date_spans):
            continue
        parts.append(sentence[start:m.start()])
        start = m.end()
    parts.append(sentence[start:])
    return parts


def _canonicalize_metric_label(label: str) -> str:
    """Conservatively canonicalize a metric label for deterministic comparison.

    Preserves relational terms (``of``, ``from``, ``to``, ``excluding``) and
    refuses arbitrary word permutations; normalizes case, punctuation, trailing
    reporting-year metadata, and leading/trailing ``GAAP``/``non-GAAP`` order.
    """
    cleaned = label.lower().replace("'", "")
    cleaned = re.sub(r"[._]+", " ", cleaned)
    cleaned = _NON_GAAP_PHRASE_RE.sub(" non-gaap ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s/&'-]", " ", cleaned)
    raw_tokens = [t for t in cleaned.split() if t and t not in _METRIC_STOPWORDS]
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok == "non-gaap":
            tokens.append(tok)
        elif "-" in tok:
            tokens.extend(
                sub for sub in tok.split("-") if sub and sub not in _METRIC_STOPWORDS
            )
        else:
            tokens.append(tok)
    if len(tokens) >= 2 and _TRAILING_YEAR_TOKEN_RE.fullmatch(tokens[-1]):
        tokens.pop()
    if len(tokens) >= 2 and _TRAILING_YEAR_TOKEN_RE.fullmatch(tokens[0]):
        tokens.pop(0)
    if len(tokens) >= 2 and tokens[-1] == "fiscal":
        tokens.pop()
    if len(tokens) >= 3 and tokens[-2:] == ["fiscal", "year"]:
        del tokens[-2:]
    modifiers: list[str] = []
    while tokens and tokens[0] in _LEADING_OR_TRAILING_MODIFIERS:
        modifiers.append(tokens.pop(0))
    trailing_mods: list[str] = []
    while tokens and tokens[-1] in _LEADING_OR_TRAILING_MODIFIERS:
        trailing_mods.insert(0, tokens.pop())
    modifiers.extend(trailing_mods)
    if modifiers and tokens:
        return " ".join([*modifiers, *tokens])
    if modifiers:
        return " ".join(modifiers)
    return " ".join(tokens)


def _normalize_metric(label: str) -> str:
    stripped = _LEADING_REPORTING_VERB_RE.sub("", label.strip())
    if stripped and any(ch.isalpha() for ch in stripped):
        label = stripped
    return _canonicalize_metric_label(label)


def _parse_single_quantity(text: str) -> Quantity | None:
    qs = _nonidentifier(extract_quantities(text), text)
    return qs[0] if qs else None


def _match_own_quantity(
    own_qs: Sequence[Quantity],
    val_start: int,
    val_end: int,
) -> Quantity | None:
    """Return the unique ``own_qs`` occurrence overlapping ``[val_start, val_end)``."""
    hits = [q for q in own_qs if q.start < val_end and val_start < q.end]
    return hits[0] if len(hits) == 1 else None


def _is_valid_metric_label(label: str) -> bool:
    if not label or not any(ch.isalpha() for ch in label):
        return False
    if label in _NON_METRIC_PERIOD_LABELS:
        return False
    return _TRAILING_YEAR_TOKEN_RE.fullmatch(label) is None


def _extract_pipe_row_entries(
    line: str,
) -> tuple[list[_MetricValue], list[tuple[Quantity, frozenset[int]]]]:
    """Extract metric-value entries and period-scoped quantities from a pipe-table row."""
    entries: list[_MetricValue] = []
    scoped_qs: list[tuple[Quantity, frozenset[int]]] = []
    stripped = _PIPE_HEADER_PREFIX_RE.sub("", line.strip())
    cells = [c.strip() for c in stripped.split("|") if c.strip()]
    if not cells:
        return entries, scoped_qs

    # Determine row metric label from the first cell (e.g. "Col1: Deferred revenue...").
    first_has_col_prefix = _COL_PREFIX_RE.match(cells[0]) is not None
    first_cell = _COL_PREFIX_RE.sub("", cells[0]).strip()
    row_metric = ""
    if ":" in first_cell:
        left, right = first_cell.split(":", 1)
        left_metric = _normalize_metric(left)
        if _is_valid_metric_label(left_metric):
            row_metric = left_metric
        if _parse_single_quantity(right) and not _extract_reporting_years(left):
            cell_val = right.strip()
            for q in _nonidentifier(extract_quantities(cell_val), cell_val):
                scoped_qs.append((q, frozenset()))
                if row_metric:
                    entries.append(_MetricValue(row_metric, q, frozenset()))
    elif first_cell:
        candidate_metric = _normalize_metric(first_cell)
        first_qs = _nonidentifier(extract_quantities(first_cell), first_cell)
        if first_has_col_prefix and first_qs and not _is_valid_metric_label(candidate_metric):
            # Headerless numeric first cell after structural ColN: prefix.
            for q in first_qs:
                scoped_qs.append((q, frozenset()))
        elif _is_valid_metric_label(candidate_metric):
            row_metric = candidate_metric
        elif first_qs:
            # Bare numeric fragment (e.g. "6,360.9 | Col4: $ 5,735.0"): keep value, do not invent label.
            for q in first_qs:
                scoped_qs.append((q, frozenset()))

    for cell in cells[1:]:
        has_col_prefix = _COL_PREFIX_RE.match(cell) is not None
        cell_clean = _COL_PREFIX_RE.sub("", cell).strip()
        if not cell_clean:
            continue
        if ":" in cell_clean:
            header, value_part = cell_clean.split(":", 1)
            header_years = _extract_reporting_years(header)
            value_part = value_part.strip()
        elif has_col_prefix:
            # Preserve numeric value after structural ColN: prefix removal without
            # inventing a metric header or assigning an unknown reporting year.
            header_years = frozenset()
            value_part = cell_clean
        else:
            continue
        if not value_part:
            continue
        for q in _nonidentifier(extract_quantities(value_part), value_part):
            scoped_qs.append((q, header_years))
            if row_metric:
                entries.append(_MetricValue(row_metric, q, header_years))
    return entries, scoped_qs


def _extract_metric_values(
    text: str,
) -> tuple[list[_MetricValue], list[tuple[Quantity, frozenset[int]]]]:
    """Extract conservative metric-to-value alignments and period-scoped quantities."""
    entries: list[_MetricValue] = []
    scoped_qs: list[tuple[Quantity, frozenset[int]]] = []

    for line in text.splitlines():
        if "|" in line:
            row_entries, row_qs = _extract_pipe_row_entries(line)
            entries.extend(row_entries)
            scoped_qs.extend(row_qs)
            continue

        for sentence in _split_sentences(line):
            comp_match = _COMPARISON_SPLIT_RE.search(sentence)
            primary_text = sentence[:comp_match.start()] if comp_match else sentence
            primary_exp_ranges = _normalize_spans(_term_expiration_spans(primary_text))
            sent_non_exp_years = _extract_non_expiration_years(primary_text, primary_exp_ranges)
            segments = _split_clauses_preserving_dates(sentence)
            prev_period_only_years: frozenset[int] = frozenset()
            prev_period_only_date: str | None = None
            in_comparison = False
            comp_pos = comp_match.start() if comp_match else None
            sent_cursor = 0

            for seg in segments:
                seg_offset = sentence.find(seg, sent_cursor)
                if seg_offset != -1:
                    sent_cursor = seg_offset + len(seg)
                    if comp_pos is not None and seg_offset >= comp_pos:
                        in_comparison = True
                seg = seg.strip()
                if not seg:
                    continue
                seen_spans: set[tuple[int, int]] = set()
                seen_metric_spans: set[tuple[str, int, int]] = set()
                seg_exp_full_spans = _term_expiration_full_spans(seg)
                seg_exp_ranges = [(sp[2], sp[3]) for sp in seg_exp_full_spans]
                seg_exp_dates = [sp[4] for sp in seg_exp_full_spans]
                seg_date_spans = _all_date_spans(seg)
                seg_action_dates = _extract_explicit_dates(
                    seg, exclude_spans=seg_exp_ranges
                )
                own_years = _extract_non_expiration_years(seg, seg_exp_ranges)
                own_qs = _nonidentifier(extract_quantities(seg), seg)
                if own_years and not own_qs:
                    # Clause like "In FY2025," or "In August 2025," sets the default
                    # period for the following clause(s) within the same sentence.
                    prev_period_only_years = own_years
                    prev_period_only_date = seg_action_dates[-1] if seg_action_dates else None
                    continue
                if seg_exp_dates and not own_years and not own_qs:
                    # Expiration-only clause does not override the action period.
                    continue

                if in_comparison:
                    seg_years = own_years
                else:
                    seg_years = own_years or prev_period_only_years or sent_non_exp_years
                seg_date = (
                    seg_action_dates[-1]
                    if seg_action_dates
                    else (prev_period_only_date if not own_years else None)
                )

                for q in own_qs:
                    scoped_qs.append((q, seg_years))

                # Attach an expiration date only when the clause contains exactly
                # one quantity and one expiration expression positioned after it.
                def _entry_expiration(entry_end: int) -> str | None:
                    if len(seg_exp_full_spans) == 1 and len(own_qs) == 1:
                        cue_start, _, _, _, exp_date_text = seg_exp_full_spans[0]
                        if entry_end <= cue_start:
                            return exp_date_text
                    return None

                for m in _KV_METRIC_RE.finditer(seg):
                    raw_metric, _ = _strip_expiration_and_date_from_metric(
                        seg,
                        m.start("metric"),
                        m.end("metric"),
                        seg_exp_full_spans,
                        seg_date_spans,
                    )
                    metric = _normalize_metric(raw_metric)
                    if not _is_valid_metric_label(metric):
                        continue
                    q = _match_own_quantity(own_qs, m.start("val"), m.end("val"))
                    if q is None:
                        q = _parse_single_quantity(m.group("val"))
                    if q is None:
                        continue
                    span_key = (m.start("val"), m.end("val"))
                    if span_key in seen_spans:
                        continue
                    seen_spans.add(span_key)
                    metric_key = (metric, span_key[0], span_key[1])
                    if metric_key in seen_metric_spans:
                        continue
                    seen_metric_spans.add(metric_key)
                    entries.append(
                        _MetricValue(
                            metric,
                            q,
                            seg_years,
                            date=seg_date,
                            expiration_date=_entry_expiration(m.end("val")),
                        )
                    )

                for m in _VAL_OF_METRIC_RE.finditer(seg):
                    raw_metric, eff_metric_end = _strip_expiration_and_date_from_metric(
                        seg,
                        m.start("metric"),
                        m.end("metric"),
                        seg_exp_full_spans,
                        seg_date_spans,
                    )
                    metric = _normalize_metric(raw_metric)
                    # Narrow correction:
                    # "paid $X in dividends" describes dividends paid.
                    # Preserve the distinction between dividends paid and dividends received.
                    if (
                        metric == "dividends"
                        and re.search(
                            r"\bpaid\s+$",
                            seg[:m.start("val")],
                            flags=re.IGNORECASE,
                        )
                    ):
                        metric = "dividends paid"
                    if not _is_valid_metric_label(metric):
                        continue
                    q = _match_own_quantity(own_qs, m.start("val"), m.end("val"))
                    if q is None:
                        q = _parse_single_quantity(m.group("val"))
                    if q is None:
                        continue
                    span_key = (m.start("val"), m.end("val"))
                    metric_key = (metric, span_key[0], span_key[1])
                    if metric_key in seen_metric_spans:
                        continue
                    seen_metric_spans.add(metric_key)
                    entries.append(
                        _MetricValue(
                            metric,
                            q,
                            seg_years,
                            date=seg_date,
                            expiration_date=_entry_expiration(eff_metric_end),
                        )
                    )
                if own_years:
                    prev_period_only_years = frozenset()
                    prev_period_only_date = None

    return entries, scoped_qs


def _period_compatible(
    item_years: frozenset[int],
    claim_years: frozenset[int],
) -> bool:
    """True when a premise item's reporting period is compatible with the claim.

    Unscoped claims match any premise item. When a claim specifies reporting
    year(s), an unscoped premise item (``item_years == frozenset()``) cannot
    establish period-specific agreement, conflict, or missing-evidence masking.
    """
    if not claim_years:
        return True
    if not item_years:
        return False
    return not item_years.isdisjoint(claim_years)


def _has_explicit_metric_conflict(
    claim_entries: Sequence[_MetricValue],
    premise_entries: Sequence[_MetricValue],
    claim_years: frozenset[int],
) -> _MetricValue | None:
    """Return a conflicting premise entry if an identified metric disagrees.

    Uses precision-derived rounding equivalence so harmless rounded equivalents
    (e.g. ``$5.00B`` vs ``$4,999M``) do not trigger false numeric conflicts.
    """
    if not claim_entries or not premise_entries:
        return None
    premise_by_metric: dict[str, list[_MetricValue]] = {}
    for pe in premise_entries:
        premise_by_metric.setdefault(_canonicalize_metric_label(pe.metric), []).append(pe)

    for ce in claim_entries:
        target_years = ce.years if ce.years else claim_years
        candidates = [
            pe
            for pe in premise_by_metric.get(_canonicalize_metric_label(ce.metric), ())
            if _period_compatible(pe.years, target_years)
        ]
        if not candidates:
            continue
        if any(_values_rounding_equivalent(ce.quantity, pe.quantity) for pe in candidates):
            continue
        return candidates[0]
    return None


def _is_aggregate_candidate(
    candidate: Quantity,
    other_quantities: Sequence[Quantity],
    claim_text: str,
) -> bool:
    """True when a claimed quantity looks like an aggregate of other claimed components."""
    if len(other_quantities) < 2:
        return False
    # Check for an aggregate cue in the local window before the quantity.
    prefix_start = max(0, candidate.start - 48)
    prefix = claim_text[prefix_start:candidate.start]
    has_cue = _AGGREGATE_CUE_RE.search(prefix) is not None
    # Check if the candidate equals the sum of two or more other components.
    tol = max(candidate.step, 1e-6)
    equals_sum = False
    if len(other_quantities) == 2:
        equals_sum = abs(candidate.value - sum(q.value for q in other_quantities)) <= tol
    else:
        for i in range(len(other_quantities)):
            for j in range(i + 1, len(other_quantities)):
                if abs(candidate.value - (other_quantities[i].value + other_quantities[j].value)) <= tol:
                    equals_sum = True
                    break
            if equals_sum:
                break
    return has_cue or equals_sum


def contradiction_guard(claim_text: str, premise_text: str) -> ContradictionGuardResult:
    """Decide whether an NLI ``contradiction`` for this pair may be trusted.

    Conservative and deterministic. Never uses raw numeric subset matching alone:
    explicitly distinguishes reporting-period mismatch, unscoped evidence for a
    period-specific claim, unrelated metrics with no alignment, explicit
    same-metric/same-period conflict (with precision-aware rounding equivalence),
    missing aggregate with matching components, and partial evidence with no
    conflicting period-compatible value. Qualitative contradictions and explicit
    conflicts on identified same-period metrics remain trusted.
    """
    claim_exp_ranges = _normalize_spans(_term_expiration_spans(claim_text))
    premise_exp_ranges = _normalize_spans(_term_expiration_spans(premise_text))
    claim_years = _extract_non_expiration_years(claim_text, claim_exp_ranges)
    premise_years = _extract_non_expiration_years(premise_text, premise_exp_ranges)
    claim_qs = _nonidentifier(extract_quantities(claim_text), claim_text)

    # Prefer entry/quantity-scoped claim years over the sentence-level year
    # union when available, so comparison-only periods (e.g. ", compared with
    # FY2024") do not widen contradiction eligibility for a FY2025 assertion.
    effective_claim_years = claim_years
    claim_entries: list[_MetricValue] = []
    claim_scoped_qs: list[tuple[Quantity, frozenset[int]]] = []
    if claim_qs:
        claim_entries, claim_scoped_qs = _extract_metric_values(claim_text)
        scoped_years = frozenset().union(
            *(ce.years for ce in claim_entries if ce.years),
            *(years for _, years in claim_scoped_qs if years),
        )
        if scoped_years:
            effective_claim_years = scoped_years

    # 1. Explicit reporting-period mismatch: both sides name non-expiration years with zero overlap.
    if (
        effective_claim_years
        and premise_years
        and effective_claim_years.isdisjoint(premise_years)
    ):
        c_str = ", ".join(str(y) for y in sorted(effective_claim_years))
        p_str = ", ".join(str(y) for y in sorted(premise_years))
        return ContradictionGuardResult(
            False,
            "REPORTING_PERIOD_MISMATCH",
            f"Claim references period {c_str} but evidence only references {p_str}.",
        )

    # 2. Qualitative claims (no non-identifier numeric quantities): preserve NLI.
    if not claim_qs:
        return ContradictionGuardResult(True)

    # 3. Extract premise metric-value alignments and period-compatible quantities once.
    premise_entries, premise_scoped_qs = _extract_metric_values(premise_text)

    period_premise_qs = [
        q
        for q, years in premise_scoped_qs
        if _period_compatible(years, effective_claim_years)
    ]
    period_premise_entries = [
        pe
        for pe in premise_entries
        if _period_compatible(pe.years, effective_claim_years)
    ]
    if not period_premise_qs and not premise_scoped_qs and not effective_claim_years:
        period_premise_qs = _nonidentifier(extract_quantities(premise_text), premise_text)

    # 3a. Disjoint-period or unscoped evidence cannot establish a period-specific
    #     contradiction (E2-D2).
    if (
        effective_claim_years
        and not period_premise_qs
        and not period_premise_entries
        and (premise_scoped_qs or not premise_years)
    ):
        c_str = ", ".join(str(y) for y in sorted(effective_claim_years))
        scoped_premise_years = frozenset().union(
            *(years for _, years in premise_scoped_qs if years),
            *(pe.years for pe in premise_entries if pe.years),
        )
        if scoped_premise_years and not any(not years for _, years in premise_scoped_qs):
            p_str = ", ".join(str(y) for y in sorted(scoped_premise_years))
            return ContradictionGuardResult(
                False,
                "REPORTING_PERIOD_MISMATCH",
                f"Claim references period {c_str} but evidence quantities only reference {p_str}.",
            )
        return ContradictionGuardResult(
            False,
            "UNSCOPED_EVIDENCE_FOR_PERIOD_CLAIM",
            (
                f"Claim references period {c_str} but evidence contains no "
                "period-compatible numeric values."
            ),
        )

    # Preserve genuine explicit conflict on any identified same-period metric
    # (excluding harmless rounding-equivalent values).
    conflict = _has_explicit_metric_conflict(
        claim_entries, premise_entries, effective_claim_years
    )
    if conflict is not None:
        return ContradictionGuardResult(True)

    # 3b (E2-D2.2.3). Coverage-gated metric alignment before value-only matching:
    # when every claim quantity occurrence and every period-compatible premise
    # quantity occurrence is individually covered by a valid metric entry (by
    # occurrence identity, never value equality) and the canonical metric sets
    # are disjoint, exact or rounded numeric collisions cannot establish a
    # contradiction.
    if (
        claim_entries
        and period_premise_entries
        and claim_scoped_qs
        and period_premise_qs
    ):
        claim_metrics = {
            m
            for m in (_canonicalize_metric_label(ce.metric) for ce in claim_entries)
            if _is_valid_metric_label(m)
        }
        premise_metrics = {
            m
            for m in (_canonicalize_metric_label(pe.metric) for pe in period_premise_entries)
            if _is_valid_metric_label(m)
        }
        if claim_metrics and premise_metrics and claim_metrics.isdisjoint(premise_metrics):
            covered_claim_ids = {
                id(ce.quantity)
                for ce in claim_entries
                if _is_valid_metric_label(_canonicalize_metric_label(ce.metric))
            }
            covered_premise_ids = {
                id(pe.quantity)
                for pe in period_premise_entries
                if _is_valid_metric_label(_canonicalize_metric_label(pe.metric))
            }
            claim_fully_covered = all(
                id(q) in covered_claim_ids for q, _ in claim_scoped_qs
            )
            premise_fully_covered = all(
                id(q) in covered_premise_ids for q in period_premise_qs
            )
            if claim_fully_covered and premise_fully_covered:
                return ContradictionGuardResult(
                    False,
                    "UNRELATED_METRIC_NO_ALIGNMENT",
                    (
                        "Evidence reports unrelated metrics with no matching or "
                        "conflicting claim metric alignment."
                    ),
                )

    # Build one-to-one value matches (exact first, then rounding-equivalent) so a
    # single premise number cannot match two distinct claimed components. Also guard
    # against mismatched metric labels sharing the same number (Case 8b).
    used_premise_idx: set[int] = set()
    matched: list[Quantity] = []
    missing: list[Quantity] = []
    matched_via_rounding = False
    for cq in claim_qs:
        match_idx: int | None = None
        is_exact = False
        for idx, pq in enumerate(period_premise_qs):
            if idx not in used_premise_idx and _values_match(cq, pq):
                match_idx = idx
                is_exact = True
                break
        if match_idx is None:
            for idx, pq in enumerate(period_premise_qs):
                if idx not in used_premise_idx and _values_rounding_equivalent(cq, pq):
                    match_idx = idx
                    break
        if match_idx is not None:
            used_premise_idx.add(match_idx)
            matched.append(cq)
            if not is_exact:
                matched_via_rounding = True
        else:
            missing.append(cq)

    # Check if both claim and premise have metric labels and any *used* premise
    # metric label does not match a claimed metric label for that same value
    # (prevents repeated numbers under unrelated labels from masquerading as
    # matching components, e.g. Case 8b).
    has_label_mismatch = False
    if claim_entries and period_premise_entries and matched:
        for pe in period_premise_entries:
            if not any(_values_rounding_equivalent(pe.quantity, mq) for mq in matched):
                continue
            claim_metrics_for_val = {
                _canonicalize_metric_label(ce.metric)
                for ce in claim_entries
                if _values_rounding_equivalent(ce.quantity, pe.quantity)
            }
            if (
                claim_metrics_for_val
                and _canonicalize_metric_label(pe.metric) not in claim_metrics_for_val
            ):
                has_label_mismatch = True
                break

    if not missing:
        if (
            matched_via_rounding
            and not has_label_mismatch
            and not _COMPARATIVE_THRESHOLD_RE.search(claim_text)
        ):
            return ContradictionGuardResult(
                False,
                "ROUNDING_EQUIVALENT_VALUES",
                (
                    "Evidence numeric values are equivalent to the claimed values "
                    "within stated rounding precision."
                ),
            )
        return ContradictionGuardResult(True)

    # 4. Missing aggregate with matching components (e.g. RW-CSCO-04, Scenario A).
    if len(matched) >= 2 and not has_label_mismatch:
        for mq in missing:
            others = [q for q in claim_qs if q is not mq]
            if _is_aggregate_candidate(mq, others, claim_text):
                # Do not withhold if the premise contains an extra period-compatible
                # numeric quantity that is not matched by any claimed value.
                unmatched_premise = [
                    pq
                    for idx, pq in enumerate(period_premise_qs)
                    if idx not in used_premise_idx
                ]
                if not unmatched_premise:
                    return ContradictionGuardResult(
                        False,
                        "MISSING_AGGREGATE_WITH_MATCHING_COMPONENTS",
                        (
                            f"Claimed aggregate {_format_value(mq)} is absent from the evidence, "
                            "while supporting components match and no conflicting value is present."
                        ),
                    )

    # 5. Partial evidence with no conflicting value (e.g. Scenario D).
    #    Exclude comparative/threshold claims (e.g. "more than 70% of 642") so NLI
    #    remains operational when evaluating those claims.
    if matched and not has_label_mismatch and not _COMPARATIVE_THRESHOLD_RE.search(claim_text):
        unmatched_premise = [
            pq
            for idx, pq in enumerate(period_premise_qs)
            if idx not in used_premise_idx
        ]
        if not unmatched_premise:
            shown = ", ".join(_format_value(q) for q in missing[:5])
            return ContradictionGuardResult(
                False,
                "PARTIAL_EVIDENCE_NO_CONFLICT",
                (
                    f"Evidence matches only part of the claim and omits {shown} "
                    "without establishing a conflicting value."
                ),
            )

    return ContradictionGuardResult(True)


# ---------------------------------------------------------------------------
# Explicit arithmetic stated by the claim
# ---------------------------------------------------------------------------

_MULTIPLIER_RE = re.compile(
    r"(?P<cmp>more than|greater than|higher than|at least|over|exceeds?|"
    r"less than|fewer than|lower than|at most|under)\s+"
    r"(?P<k>\d[\d,]*(?:\.\d+)?)\s*(?:times|x|×|-fold)\b",
    re.IGNORECASE,
)
_COMPARATOR_RE = re.compile(
    r"\b(?P<cmp>higher|greater|larger|bigger|more|above|exceeds?|"
    r"lower|less|smaller|below|cheaper|fewer)\s+than\b",
    re.IGNORECASE,
)
_PCT_OF_WHOLE_RE = re.compile(
    r"^\s*\d[\d,]*(?:\.\d+)?\s*(?:%|percent\b)\s+of\b",
    re.IGNORECASE,
)
_CLAUSE_SEP_RE = re.compile(r"[,;:.?!]")
_SUBTRACT_RE = re.compile(r"\b(?:after subtracting|minus|less|net of)\b", re.IGNORECASE)
_ADD_RE = re.compile(r"\b(?:plus|sum of|adding|added to)\b", re.IGNORECASE)
_GREATER = {"higher", "greater", "larger", "bigger", "more", "above", "exceed", "exceeds"}
_LESS = {"lower", "less", "smaller", "below", "cheaper", "fewer"}


@dataclass(frozen=True)
class ArithmeticFinding:
    verdict: Verdict
    kind: str
    expression: str
    window_id: str
    reason: str


def _decimal(q: Quantity) -> Decimal | None:
    try:
        return Decimal(repr(q.value))
    except InvalidOperation:
        return None


def _grounded_window(
    operands: Sequence[Quantity],
    windows: Sequence[tuple[str, str]],
) -> str | None:
    """Return the first window id whose text contains every operand value."""
    for window_id, text in windows:
        premise_qs = extract_quantities(text)
        if all(any(_values_match(op, pq) for pq in premise_qs) for op in operands):
            return window_id
    return None


def _date_spans(text: str) -> list[tuple[int, int]]:
    """Return character spans belonging to calendar dates in ``text``."""
    return [m.span() for m in _DATE_RE.finditer(text)]


def _overlaps_any(q: Quantity, spans: Sequence[tuple[int, int]]) -> bool:
    return any(q.start < end and start < q.end for start, end in spans)


def _nonidentifier(
    quantities: Sequence[Quantity],
    text: str | None = None,
) -> list[Quantity]:
    date_spans = _date_spans(text) if text is not None else ()
    return [
        q
        for q in quantities
        if not q.is_year_like() and not _overlaps_any(q, date_spans)
    ]


def evaluate_arithmetic_claim(
    claim_text: str,
    windows: Sequence[tuple[str, str]],
) -> ArithmeticFinding | None:
    """Evaluate an explicit comparison/multiplier/equation stated in the claim.

    ``windows`` are ``(window_id, text)`` pairs of *relevant* evidence windows.
    Returns ``None`` (abstain) unless the relation is recognised, computable
    and its operands are all present in one relevant window.
    """
    if not windows:
        return None
    quantities = _nonidentifier(extract_quantities(claim_text), claim_text)

    # 1. "A ... more than K times ... B"
    m = _MULTIPLIER_RE.search(claim_text)
    if m:
        k = Decimal(m.group("k").replace(",", ""))
        operands = [q for q in quantities if not (m.start() <= q.start < m.end())]
        before = [q for q in operands if q.end <= m.start()]
        after = [q for q in operands if q.start >= m.end()]
        if before and after:
            a, b = before[-1], after[0]
            da, db = _decimal(a), _decimal(b)
            wid = _grounded_window([a, b], windows)
            if da is not None and db is not None and wid is not None:
                cmp_word = m.group("cmp").lower()
                bound = k * db
                truth = {
                    "more than": da > bound, "greater than": da > bound,
                    "higher than": da > bound, "over": da > bound,
                    "exceeds": da > bound, "exceed": da > bound,
                    "at least": da >= bound,
                    "less than": da < bound, "fewer than": da < bound,
                    "lower than": da < bound, "under": da < bound,
                    "at most": da <= bound,
                }.get(cmp_word)
                if truth is not None:
                    return ArithmeticFinding(
                        Verdict.SUPPORTED if truth else Verdict.CONTRADICTED,
                        "multiplier",
                        f"{da} {cmp_word} {k} x {db} (= {bound})",
                        wid,
                        f"Computed {da} versus {k} x {db} = {bound}: "
                        f"claim is {'true' if truth else 'false'}.",
                    )

    # 2. "A is lower/higher than B"
    cm = _COMPARATOR_RE.search(claim_text)
    if cm and not m:
        before = [q for q in quantities if q.end <= cm.start()]
        after_all = [q for q in quantities if q.start >= cm.end()]
        if before and after_all:
            a = before[-1]
            b = after_all[0]
            raw_gap = claim_text[a.end:cm.start()]
            gap = raw_gap.strip(" ,()")
            # Abstain when:
            # - a quantity directly precedes the comparator ("18.0 C higher than ...")
            # - a clause separator sits between `a` and the comparator
            # - the comparator introduces a percentage-of-whole threshold ("more than 70% of 642")
            # - the immediately following operand has a different unit/kind (never skip past it)
            if (
                gap
                and not _CLAUSE_SEP_RE.search(raw_gap)
                and not _PCT_OF_WHOLE_RE.match(claim_text[cm.end():])
                and b.kind == a.kind
            ):
                da, db = _decimal(a), _decimal(b)
                wid = _grounded_window([a, b], windows)
                if da is not None and db is not None and wid is not None:
                    word = cm.group("cmp").lower()
                    greater = word in _GREATER
                    less = word in _LESS
                    if greater or less:
                        truth = da > db if greater else da < db
                        return ArithmeticFinding(
                            Verdict.SUPPORTED if truth else Verdict.CONTRADICTED,
                            "comparison",
                            f"{da} {'>' if greater else '<'} {db}",
                            wid,
                            f"Computed {da} {'>' if greater else '<'} {db}: "
                            f"claim is {'true' if truth else 'false'}.",
                        )

    # 3. Simple three-quantity equations: A - B = C, A + B = C
    if len(quantities) == 3 and len({q.kind for q in quantities}) == 1:
        sub = _SUBTRACT_RE.search(claim_text)
        add = _ADD_RE.search(claim_text)
        if bool(sub) != bool(add):
            a, b, c = quantities
            da, db, dc = _decimal(a), _decimal(b), _decimal(c)
            wid = _grounded_window([a, b, c], windows)
            if None not in (da, db, dc) and wid is not None:
                expected = da - db if sub else da + db
                # Rounding tolerance: half a unit of the claimed value's last digit.
                tol = Decimal(repr(c.step)) / 2
                truth = abs(expected - dc) <= tol
                op = "-" if sub else "+"
                return ArithmeticFinding(
                    Verdict.SUPPORTED if truth else Verdict.CONTRADICTED,
                    "equation",
                    f"{da} {op} {db} = {expected} (claimed {dc})",
                    wid,
                    f"Computed {da} {op} {db} = {expected}; claim states {dc}.",
                )
    return None
