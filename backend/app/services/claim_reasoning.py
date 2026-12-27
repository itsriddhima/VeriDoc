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
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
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
    rf"|\b{_MONTH_PATTERN}\s+(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?,?\s+(?:19|20)\d{{2}}\b"
    rf"|\b(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?\s+{_MONTH_PATTERN},?\s+(?:19|20)\d{{2}}\b"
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
        quantities.append(
            Quantity(
                value=value * scale,
                kind=kind,
                scaled=scaled,
                start=m.start("num") if not m.group("cur") else m.start("cur"),
                end=m.end(),
                decimals=decimals,
                step=scale * 10.0 ** (-decimals),
            )
        )
    for m in _WORD_QTY_RE.finditer(text):
        quantities.append(
            Quantity(
                value=float(_NUMBER_WORDS[m.group(1).lower()]),
                kind="",
                scaled=False,
                start=m.start(),
                end=m.end(),
                decimals=0,
                step=1.0,
            )
        )
    quantities.sort(key=lambda q: q.start)
    return quantities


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
    if (negation_count(claim_text) % 2) != (negation_count(premise_text) % 2):
        return EntailmentGuardResult(
            False,
            "NEGATION_POLARITY_MISMATCH",
            "Claim and evidence disagree in negation polarity; "
            "entailment is not trusted.",
        )
    return EntailmentGuardResult(True)


def _format_value(q: Quantity) -> str:
    return f"{q.value:g}{q.kind if q.kind in ('%',) else ''}"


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
