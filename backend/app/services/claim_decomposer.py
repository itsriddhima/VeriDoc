"""Conservative deterministic decomposition of compound sentences."""

import re
from dataclasses import dataclass


_COORDINATOR = re.compile(
    r",\s+(?P<coord>and|while|whereas|but)\s+",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")

_FINITE_PREDICATES = (
    "am",
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "approved",
    "approves",
    "approve",
    "launched",
    "funded",
    "funds",
    "fund",
    "acquire",
    "acquired",
    "adopted",
    "adopts",
    "adopt",
    "became",
    "becomes",
    "remain",
    "remains",
    "remained",
    "bought",
    "buys",
    "buy",
    "arrived",
    "arrives",
    "arrive",
    "stopped",
    "stops",
    "stop",
    "began",
    "begins",
    "begin",
    "completed",
    "completes",
    "complete",
    "joined",
    "joins",
    "join",
    "needed",
    "needs",
    "need",
    "receive",
    "receives",
    "received",
    "served",
    "serves",
    "serve",
    "increased",
    "increases",
    "decreased",
    "decreases",
    "declined",
    "declines",
    "grew",
    "grows",
    "rose",
    "rises",
    "fell",
    "falls",
    "generated",
    "generates",
    "reported",
    "reports",
    "reduced",
    "reduces",
    "expanded",
    "expands",
    "issued",
    "issues",
    "audited",
    "audits",
    "authorized",
    "authorizes",
    "provides",
    "provided",
    "offers",
    "offered",
    "requires",
    "required",
    "includes",
    "included",
    "achieved",
    "achieves",
    "retained",
    "retains",
    "produced",
    "produces",
    "showed",
    "shows",
    "exceeded",
    "exceeds",
    "visited",
    "stayed",
    "froze",
    "prohibits",
    "prohibited",
    "accounted",
    "accounts",
    "operates",
    "operated",
)
_PREDICATE_ALTERNATION = "|".join(
    sorted(_FINITE_PREDICATES, key=len, reverse=True)
)
_FINITE_PREDICATE = re.compile(
    rf"\b(?:{_PREDICATE_ALTERNATION})\b",
    re.IGNORECASE,
)
_DO_NEGATION_PREDICATE = re.compile(
    rf"\b(?:do|does|did)\s+not\s+(?:{_PREDICATE_ALTERNATION})\b",
    re.IGNORECASE,
)
_MODAL_NEGATION_PREDICATE = re.compile(
    rf"\b(?:can|could|may|might|must|shall|should|will|would)"
    rf"\s+(?:not\s+)?(?:{_PREDICATE_ALTERNATION})\b",
    re.IGNORECASE,
)
_DEPENDENT_CLAUSE_START = re.compile(
    r"^\s*(?:if|unless|when|whenever|while|although|though|because|"
    r"since|as|after|before|until|once|whereas)\b",
    re.IGNORECASE,
)
_DEPENDENCY_CUE = re.compile(
    r"\b(?:if|unless|when|whenever|while|although|though|because|"
    r"since|as|after|before|until|once|whereas)\b",
    re.IGNORECASE,
)
_CAUSAL_TRANSITION_START = re.compile(
    r"^\s*(?:as\s+a\s+result|therefore|thus|hence|consequently|"
    r"accordingly|for\s+this\s+reason|so)\b",
    re.IGNORECASE,
)
_TRAILING_PUNCTUATION = re.compile(r"[.!?]+$")
_PROGRESSIVE_TENSE = re.compile(
    r"\b(?:am|is|are|was|were)\s+[a-z]+ing\b",
    re.IGNORECASE,
)
_TEMPORAL_WHILE_CUE = re.compile(
    r"\b(?:meanwhile|simultaneously|at\s+the\s+same\s+time|during\s+that\s+time)\b",
    re.IGNORECASE,
)
_CLAUSE_NEGATION = re.compile(
    r"\b(?:not|never|no|none|neither|nor|cannot|can't|don't|doesn't|didn't)\b",
    re.IGNORECASE,
)

_CUE_RE = re.compile(
    r"(?P<punct>[,;])?\s+(?P<cue>and|but|while|whereas|yet|although|though|"
    r"because|however)(?P<after_punct>,)?\s+",
    re.IGNORECASE,
)
_ANAPHORIC_START = re.compile(
    r"^\s*(?:they|their|them|its|it|he|she|his|her|this|these|those|such)\b",
    re.IGNORECASE,
)
_RESOLVABLE_PRONOUN_RE = re.compile(
    r"^\s*(?P<pron>they|their|its)\s+(?P<rest>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_LEADING_ADVERBIAL_RE = re.compile(
    r"^\s*(?:in|on|during|for|as\s+of|at|by|from|since)\s+[^,]{1,40},\s*",
    re.IGNORECASE,
)
_RELATIVE_CLAUSE_TAIL_RE = re.compile(
    r"\s+\b(?:who|which|that)\b.*$",
    re.IGNORECASE,
)
_PRONOUN_SUBJECT_START = re.compile(
    r"^\s*(?:he|she|it|they|we|you|i|this|that|these|those)\b",
    re.IGNORECASE,
)
_SUBJECT_STARTERS = frozenset(
    {"the", "a", "an", "this", "that", "these", "those", "its", "their", "his",
     "her", "our", "he", "she", "it", "they", "we", "all", "each", "every", "no"}
)
_IRREGULAR_PAST = frozenset(
    {"grew", "rose", "fell", "held", "made", "took", "paid", "sold", "spent",
     "led", "ran", "saw", "got", "gave", "went", "kept", "built", "set", "cut",
     "won", "lost", "wrote", "sent", "told", "found", "froze"}
)
# Participial adjectives that are not predicates when they follow a determiner/number.
_PARTICIPLE_ADJECTIVES = frozenset(
    {"unpaid", "paid", "limited", "required", "related", "based", "listed",
     "unused", "accrued", "combined", "estimated", "expected", "projected"}
)


def _verb_like(word: str) -> bool:
    lower = word.lower()
    if lower in _PARTICIPLE_ADJECTIVES:
        return False
    return (
        lower in _IRREGULAR_PAST
        or (lower.endswith("ed") and len(lower) > 4)
        or _FINITE_PREDICATE.fullmatch(lower) is not None
    )


def _looks_like_clause(text: str) -> bool:
    """Heuristic: ``text`` has a subject followed by a finite verb."""
    if _find_explicit_predicate(text) is not None:
        return True
    words = _WORD.findall(text)
    if len(words) < 2:
        return False
    first = words[0]
    subject_ok = first[:1].isupper() or first.lower() in _SUBJECT_STARTERS
    if not subject_ok:
        return False
    return any(_verb_like(w) for w in words[1:])


def _starts_with_verb(text: str) -> bool:
    words = _WORD.findall(text)
    return bool(words) and _verb_like(words[0])


def _has_unresolved_coordination(sentence: str) -> bool:
    """True when clause-level coordination is present (and was not safely split).

    Plain noun/adjective coordination ("terms and conditions", "A, B and C",
    "between X and Y") is *not* a decomposition limitation.
    """
    for match in _CUE_RE.finditer(sentence):
        cue = match.group("cue").lower()
        if cue in {"however", "yet"} and not match.group("punct"):
            continue
        left = sentence[: match.start()]
        right = sentence[match.end():]
        # An unpunctuated coordinator (e.g. "operated at 68°C and pH 8.0, X achieved ...")
        # coordinates only its local conjunct up to the next clause boundary; do not
        # borrow a finite verb from a separate comma/semicolon-delimited main clause.
        if not match.group("punct"):
            candidate = right
            # If a comma immediately follows the coordinator (e.g. "purified and, after
            # additional processing, characterized"), treat it as opening a parenthetical
            # interruption rather than terminating an empty right conjunct.
            if match.group("after_punct"):
                parenthetical = re.match(r"[^,;]+[,;]\s*", candidate)
                if parenthetical:
                    candidate = candidate[parenthetical.end():]
            right_conjunct = re.split(r"[,;]", candidate, maxsplit=1)[0].strip()
        else:
            right_conjunct = right
        if _looks_like_clause(left) and (
            _looks_like_clause(right_conjunct) or _starts_with_verb(right_conjunct)
        ):
            return True
    return False


_PREDICATE_CANONICAL: dict[str, str] = {
    "am": "be",
    "is": "be",
    "are": "be",
    "was": "be",
    "were": "be",
    "has": "have",
    "have": "have",
    "had": "have",
    "receives": "receive",
    "received": "receive",
    "approves": "approve",
    "approved": "approve",
    "funds": "fund",
    "funded": "fund",
    "acquired": "acquire",
    "adopts": "adopt",
    "adopted": "adopt",
    "becomes": "become",
    "became": "become",
    "remains": "remain",
    "remained": "remain",
    "buys": "buy",
    "bought": "buy",
    "arrives": "arrive",
    "arrived": "arrive",
    "stops": "stop",
    "stopped": "stop",
    "begins": "begin",
    "began": "begin",
    "completes": "complete",
    "completed": "complete",
    "joins": "join",
    "joined": "join",
    "needs": "need",
    "needed": "need",
}


def _find_explicit_predicate(clause: str) -> re.Match[str] | None:
    """Return the first recognized finite predicate preceded by subject text."""

    raw_matches = [
        match
        for pattern in (
            _DO_NEGATION_PREDICATE,
            _MODAL_NEGATION_PREDICATE,
            _FINITE_PREDICATE,
        )
        for match in pattern.finditer(clause)
    ]
    # Keep outermost spans so auxiliary/modal negation prefixes ("do not",
    # "does not", "cannot") are never mistaken for the clause subject.
    outer_matches: list[re.Match[str]] = []
    for match in sorted(raw_matches, key=lambda m: (m.start(), -m.end())):
        if any(m.start() <= match.start() and match.end() <= m.end() for m in outer_matches):
            continue
        outer_matches.append(match)

    for predicate in outer_matches:
        if re.search(r"\bto\s+$", clause[:predicate.start()], re.IGNORECASE):
            continue

        subject = clause[:predicate.start()].strip()
        if _WORD.search(subject):
            return predicate

    return None


def _has_explicit_subject_and_predicate(clause: str) -> bool:
    """Require one or more subject words before a recognized finite predicate."""
    return _find_explicit_predicate(clause) is not None


def _canonical_predicate(match: re.Match[str]) -> str:
    """Normalize a matched finite/aux-negated predicate to its head verb key."""
    tokens = match.group(0).lower().split()
    head = tokens[-1]
    return _PREDICATE_CANONICAL.get(head, head)


def _is_safe_contrastive_while(left: str, right: str) -> bool:
    """Allow splitting ``, while `` only for clearly contrastive parallel clauses.

    Temporal uses (progressive aspect, explicit simultaneity markers, or
    unrelated simultaneous event predicates without polarity contrast) remain
    unsplit.
    """
    if _PROGRESSIVE_TENSE.search(left) or _PROGRESSIVE_TENSE.search(right):
        return False
    if _TEMPORAL_WHILE_CUE.search(left) or _TEMPORAL_WHILE_CUE.search(right):
        return False

    left_pred = _find_explicit_predicate(left)
    right_pred = _find_explicit_predicate(right)
    if left_pred is None or right_pred is None:
        return False

    same_predicate = _canonical_predicate(left_pred) == _canonical_predicate(right_pred)
    polarity_contrast = bool(_CLAUSE_NEGATION.search(left)) != bool(
        _CLAUSE_NEGATION.search(right)
    )
    return same_predicate or polarity_contrast


def _has_ambiguous_relationship(sentence: str, left: str, right: str) -> bool:
    """Detect dependent or causal structures around the proposed coordination."""
    del sentence  # Clauses are checked independently so the consumed coordinator is ignored.

    if (
        _DEPENDENT_CLAUSE_START.search(left)
        or _DEPENDENT_CLAUSE_START.search(right)
        or _CAUSAL_TRANSITION_START.search(right)
    ):
        return True

    for clause in (left, right):
        for cue in _DEPENDENCY_CUE.finditer(clause):
            next_boundary = re.search(r"[,;.!?]", clause[cue.end():])
            segment_end = (
                cue.end() + next_boundary.start()
                if next_boundary
                else len(clause)
            )
            cue_clause = clause[cue.start():segment_end].strip()
            if _has_explicit_subject_and_predicate(cue_clause):
                return True

    return False


def _normalize_punctuation(claim: str, terminal: str) -> str:
    """Trim the consumed coordinator punctuation and apply a shared terminator."""

    return f"{claim.strip().rstrip(' ,;:.!?')}{terminal}"


def _extract_clean_subject(left: str) -> str | None:
    """Extract an unambiguous single noun-phrase subject from ``left``."""
    trimmed = _LEADING_ADVERBIAL_RE.sub("", left).strip()
    pred = _find_explicit_predicate(trimmed)
    if pred is None:
        return None
    subj = trimmed[: pred.start()].strip()
    if not subj or _PRONOUN_SUBJECT_START.search(subj):
        return None
    # Strip trailing relative clause for cleaner possessive antecedent phrasing
    # ("Full-Time Regular employees who have completed..." -> "Full-Time Regular employees").
    head = _RELATIVE_CLAUSE_TAIL_RE.sub("", subj).strip()
    candidate = head or subj
    if "," in candidate or re.search(r"\b(?:and|or)\b", candidate, re.IGNORECASE):
        return None
    if len(candidate.split()) > 10:
        return None
    return candidate


def _resolve_leading_pronoun(left: str, right: str) -> str | None:
    """Conservatively resolve leading ``they``/``their``/``its`` in ``right``."""
    match = _RESOLVABLE_PRONOUN_RE.match(right)
    if match is None:
        return None
    pron = match.group("pron").lower()
    rest = match.group("rest").strip()
    subject = _extract_clean_subject(left)
    if subject is None or not rest:
        return None
    if pron == "they":
        return f"{subject} {rest}"
    possessive = f"{subject}'" if subject.lower().endswith("s") else f"{subject}'s"
    return f"{possessive} {rest}"


def decompose_sentence(sentence: str) -> list[str]:
    """Split only a clear pair of explicitly stated factual clauses.

    Ambiguous coordination, implicit shared subjects, lists, temporal ``while``
    clauses, and dependent or causal relationships are returned unchanged.
    """

    if not sentence.strip():
        return []

    separators = list(_COORDINATOR.finditer(sentence))
    if len(separators) != 1:
        return [sentence]

    separator = separators[0]
    coord = separator.group("coord").lower()
    left = sentence[:separator.start()].strip()
    right = sentence[separator.end():].strip()

    if _has_ambiguous_relationship(sentence, left, right):
        return [sentence]

    if not (
        _has_explicit_subject_and_predicate(left)
        and _has_explicit_subject_and_predicate(right)
    ):
        return [sentence]

    if coord == "while" and not _is_safe_contrastive_while(left, right):
        return [sentence]

    # Resolve simple unambiguous leading pronouns (they/their/its) back to the
    # left clause's subject; keep any other anaphoric start unsplit so the
    # caller reports the decomposition limitation conservatively.
    if _ANAPHORIC_START.search(right):
        resolved = _resolve_leading_pronoun(left, right)
        if resolved is None:
            return [sentence]
        right = resolved

    terminal_match = _TRAILING_PUNCTUATION.search(sentence.rstrip())
    terminal = terminal_match.group(0) if terminal_match else "."
    return [
        _normalize_punctuation(left, terminal),
        _normalize_punctuation(right, terminal),
    ]



DECOMPOSITION_LIMITATION_MSG = (
    "Existing deterministic claim decomposer cannot guarantee full atomic "
    "decomposition for this compound sentence; treating output conservatively."
)


@dataclass(frozen=True)
class DecompositionAnalysis:
    """Atomic claims plus an explicit flag for unresolved compound structure."""

    claims: tuple[str, ...]
    limitation: str | None = None


def analyze_sentence(sentence: str) -> DecompositionAnalysis:
    """Decompose ``sentence`` and report whether compound structure remains.

    The limitation is raised only for genuine clause-level coordination that
    the conservative splitter declined to split. The earlier pipeline check
    flagged *any* sentence containing "and"/"but"/"while"/..., which downgraded
    ordinary noun coordination ("meal break and two rest breaks") to
    ``INSUFFICIENT_EVIDENCE`` even when the evidence supported it.
    """
    claims = decompose_sentence(sentence)
    if not claims:
        return DecompositionAnalysis(claims=())
    limited = any(_has_unresolved_coordination(part) for part in claims)
    return DecompositionAnalysis(
        claims=tuple(claims),
        limitation=DECOMPOSITION_LIMITATION_MSG if limited else None,
    )
