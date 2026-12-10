"""Conservative deterministic decomposition of compound sentences."""

import re


_COORDINATOR = re.compile(r",\s+and\s+", re.IGNORECASE)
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


def _has_explicit_subject_and_predicate(clause: str) -> bool:
    """Require one or more subject words before a recognized finite predicate."""

    predicate_matches = [
        match
        for pattern in (
            _FINITE_PREDICATE,
            _DO_NEGATION_PREDICATE,
            _MODAL_NEGATION_PREDICATE,
        )
        for match in pattern.finditer(clause)
    ]
    for predicate in sorted(predicate_matches, key=lambda match: match.start()):
        if re.search(r"\bto\s+$", clause[:predicate.start()], re.IGNORECASE):
            continue

        subject = clause[:predicate.start()].strip()
        if _WORD.search(subject):
            return True

    return False


def _has_ambiguous_relationship(sentence: str, left: str, right: str) -> bool:
    """Detect dependent or causal structures around the proposed coordination."""

    if (
        _DEPENDENT_CLAUSE_START.search(left)
        or _DEPENDENT_CLAUSE_START.search(right)
        or _CAUSAL_TRANSITION_START.search(right)
    ):
        return True

    for cue in _DEPENDENCY_CUE.finditer(sentence):
        next_boundary = re.search(r"[,;.!?]", sentence[cue.end():])
        segment_end = (
            cue.end() + next_boundary.start()
            if next_boundary
            else len(sentence)
        )
        cue_clause = sentence[cue.start():segment_end].strip()
        if _has_explicit_subject_and_predicate(cue_clause):
            return True

    return False


def _normalize_punctuation(claim: str, terminal: str) -> str:
    """Trim the consumed coordinator punctuation and apply a shared terminator."""

    return f"{claim.strip().rstrip(' ,;:.!?')}{terminal}"


def decompose_sentence(sentence: str) -> list[str]:
    """Split only a clear pair of explicitly stated factual clauses.

    Ambiguous coordination, implicit shared subjects, lists, and dependent or
    causal relationships are returned unchanged.
    """

    if not sentence.strip():
        return []

    separators = list(_COORDINATOR.finditer(sentence))
    if len(separators) != 1:
        return [sentence]

    separator = separators[0]
    left = sentence[:separator.start()].strip()
    right = sentence[separator.end():].strip()

    if _has_ambiguous_relationship(sentence, left, right):
        return [sentence]

    if not (
        _has_explicit_subject_and_predicate(left)
        and _has_explicit_subject_and_predicate(right)
    ):
        return [sentence]

    terminal_match = _TRAILING_PUNCTUATION.search(sentence.rstrip())
    terminal = terminal_match.group(0) if terminal_match else "."
    return [
        _normalize_punctuation(left, terminal),
        _normalize_punctuation(right, terminal),
    ]
