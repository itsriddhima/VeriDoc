"""Shared, abbreviation-safe sentence boundary detection.

Both the claim-side splitter (``text_preprocessor``) and the evidence-side
splitter (``evidence_windowing``) must agree on what a sentence boundary is.
Previously only the evidence side knew about abbreviations, so claims such as
"Kestrel Robotics, Inc. was founded in 2018 by CEO Dr. Marcus Chen." were cut
into three fragments before verification.
"""

from __future__ import annotations

import re


ABBREVIATIONS = frozenset(
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.",
        "etc.", "e.g.", "i.e.", "u.s.", "u.k.", "u.n.", "no.", "nos.", "fig.",
        "figs.", "sec.", "art.", "inc.", "ltd.", "corp.", "co.", "llc.", "plc.",
        "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sept.", "sep.",
        "oct.", "nov.", "dec.", "p.", "pp.", "cf.", "al.", "v.", "vol.", "approx.",
        "dept.", "est.", "gov.", "gen.", "lt.", "capt.", "rev.", "ed.", "eds.",
        "ph.d.", "m.d.", "a.m.", "p.m.", "ca.", "viz.", "resp.", "ref.", "eq.",
    }
)

# A boundary candidate: sentence punctuation, optional closing quotes/brackets,
# whitespace, then something that can start a sentence.
BOUNDARY_RE = re.compile(r'([.!?]+[\"\')\]]*)\s+(?=[A-Z0-9\"\'\(\[])')

_LIST_MARKER_RE = re.compile(r"\d{1,2}(?:\.\d{1,2})*\.")


def is_abbreviation_or_initial(text: str, punct_end: int) -> bool:
    """Return True when the period ending at ``punct_end`` does not end a sentence."""
    prefix = text[:punct_end].rstrip()
    if not prefix:
        return False
    token = prefix.split()[-1].lstrip("\"'([")
    lower = token.lower()
    if lower in ABBREVIATIONS:
        return True
    if len(token) == 2 and token[0].isalpha() and token[1] == ".":
        return True
    if re.fullmatch(r"(?:[A-Za-z]\.){2,}", token):
        return True
    # "1. Letter to Shareholders" / "3.2. Customer Metrics": a numeric ordinal
    # that opens the text or a line is a heading marker, not a sentence end.
    # Mid-sentence "... is 3.14. The next" stays a real boundary.
    if _LIST_MARKER_RE.fullmatch(token):
        token_start = len(prefix) - len(token)
        before = prefix[:token_start].rstrip(" \t")
        if not before or before.endswith("\n"):
            return True
    return False


def find_sentence_boundaries(text: str) -> list[tuple[int, int]]:
    """Return ``(sentence_end, next_sentence_start)`` offsets for true boundaries."""
    boundaries: list[tuple[int, int]] = []
    for match in BOUNDARY_RE.finditer(text):
        punct = match.group(1)
        punct_end = match.start(1) + len(punct)
        if punct.startswith("...") or (
            punct == "." and is_abbreviation_or_initial(text, punct_end)
        ):
            continue
        boundaries.append((punct_end, match.end()))
    return boundaries
