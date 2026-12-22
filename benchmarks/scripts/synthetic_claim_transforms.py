"""Controlled programmatic claim transformations from real source chunks for VeriDoc M1.3.

Every generated candidate assigns ``gold_label`` strictly from a formal semantic
transformation applied to a self-contained factual anchor sentence inside a real
VeriDoc ``TextChunker`` passage—never from free-form LLM guessing.

To prevent template and transformation-surface leakage across splits, ``calibration``
and ``held_out_test`` use strictly disjoint template IDs and lexical operator tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import random
import re
import sys
from typing import Any
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPTS_DIR.parents[1] / "backend"
for _p in (str(SCRIPTS_DIR), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.services.text_chunker import TextChunker  # noqa: E402
from app.services.text_preprocessor import split_sentences  # noqa: E402
from nli_eval_metrics import normalize_text_for_dedup  # noqa: E402
from synthetic_data_schema import SourceDocumentRecord  # noqa: E402


@dataclass(frozen=True)
class ProgrammaticCandidate:
    """One pre-QC programmatic evidence-claim candidate with full transformation trace."""

    example_id: str
    source: SourceDocumentRecord
    chunk_index: int
    premise: str
    hypothesis: str
    gold_label: str
    category: str
    generation_method: str
    transformation_metadata: dict[str, Any]


_DISALLOWED_LEADING_PREFIXES: tuple[str, ...] = (
    "it ", "its ", "this ", "these ", "those ", "they ", "their ", "them ",
    "he ", "his ", "she ", "her ", "we ", "our ", "you ", "your ",
    "such ", "here ", "there ", "which ", "who ", "whom ", "whose ",
    "however", "moreover", "furthermore", "therefore", "thus", "consequently",
    "nevertheless", "nonetheless", "for example", "for instance", "in addition",
    "similarly", "conversely", "meanwhile", "otherwise", "instead", "also ",
    "another ", "other ", "both ", "either ", "neither ", "see ", "note ",
    "figure ", "table ", "section ", "appendix ", "chapter ",
)

_DANGLING_INTERNAL_PHRASES: tuple[str, ...] = (
    "this method", "this approach", "this process", "this rule", "this section",
    "this document", "this pep", "this article", "these results", "these changes",
    "the above", "the following", "the former", "the latter", "as shown in",
    "as described above", "as noted above", "see below", "see above",
    "table 1", "table 2", "figure 1", "figure 2",
)

_BOUND_HEDGES: tuple[str, ...] = (
    "at least", "at most", "more than", "less than", "fewer than", "over ",
    "under ", "up to", "approximately", "roughly", "about ", "around ",
    "nearly", "almost", "between ", "or more", "or less",
)

_EXISTENTIAL_OR_HEDGE_TOKENS: tuple[str, ...] = (
    "some ", "many ", "several ", "certain ", "a few ", "various ",
    "often ", "sometimes ", "occasionally ", "may ", "might ", "could ",
    "partially ", "typically ", "usually ", "generally ",
)

_EXCLUSIVITY_MARKERS: tuple[str, ...] = (
    " only ", " solely ", " exclusively ", " never ", " none ", " no other ",
    " nothing else ",
)

_EXCEPTION_MARKERS: tuple[str, ...] = (
    "except", "unless", "but not", "however", "not all", "only some", "other than",
)

_YEAR_RE = re.compile(r"\b(1[789]\d{2}|20[0-2]\d|203[0-5])\b")
_QUANTITY_RE = re.compile(
    r"\b(\d{1,4}(?:\.\d+)?)\s*(%|percent|million|billion|km|kilometers|meters|miles|"
    r"hours|days|months|years|seconds|minutes|mw|gw|kw|hz|mhz|ghz|mb|gb|bytes|kg|mg|tons|"
    r"countries|states|species|patients|vessels|stations|channels|layers|nodes|devices|"
    r"engines|turbines|reactors|bridges|cables|cells|genes|molecules|components|members)\b",
    flags=re.IGNORECASE,
)
_CARDINAL_WORD_NUMS_CAL: tuple[tuple[str, str], ...] = (
    ("two", "seven"),
    ("three", "nine"),
    ("four", "eleven"),
    ("five", "fourteen"),
    ("six", "fifteen"),
)
_CARDINAL_WORD_NUMS_TEST: tuple[tuple[str, str], ...] = (
    ("two", "eight"),
    ("three", "twelve"),
    ("four", "thirteen"),
    ("five", "sixteen"),
    ("six", "nineteen"),
    ("ten", "thirty-five"),
)
_LEADING_YEAR_PP_RE = re.compile(r"^In (\d{4}),\s+([A-Z][A-Za-z0-9_-]+.*)$")
_TRAILING_YEAR_PP_RE = re.compile(r"^([A-Z].+?)\s+in (\d{4})\.$")
_PARENTHETICAL_RE = re.compile(r"\s*\([^()]{3,55}\)")

# Strictly disjoint paraphrase synonym tables by split
_CAL_PARAPHRASE_SUBS: tuple[tuple[str, str, str], ...] = (
    (r"\bapproximately\b", "roughly", "cal_para_approx_roughly"),
    (r"\bconsists of\b", "comprises", "cal_para_consists_comprises"),
    (r"\bprior to\b", "before", "cal_para_prior_before"),
    (r"\bis used to\b", "serves to", "cal_para_used_serves"),
    (r"\bare used to\b", "serve to", "cal_para_are_used_serve"),
    (r"\bknown as\b", "referred to as", "cal_para_known_referred"),
    (r"\blocated in\b", "situated in", "cal_para_located_situated"),
    (r"\brequires\b", "mandates", "cal_para_requires_mandates"),
    (r"\brequire\b", "mandate", "cal_para_require_mandate"),
    (r"\bprovides\b", "supplies", "cal_para_provides_supplies"),
    (r"\bprovide\b", "supply", "cal_para_provide_supply"),
    (r"\bfrequently\b", "often", "cal_para_frequently_often"),
    (r"\bprimarily\b", "chiefly", "cal_para_primarily_chiefly"),
    (r"\bin order to\b", "so as to", "cal_para_inorder_soas"),
    (r"\bdue to\b", "owing to", "cal_para_dueto_owingto"),
    (r"\bsuch as\b", "including", "cal_para_suchas_including"),
    (r"\bdesigned to\b", "intended to", "cal_para_designed_intended"),
    (r"\bcapable of\b", "able to", "cal_para_capable_able"),
    (r"\butilized\b", "used", "cal_para_utilized_used"),
    (r"\binitial\b", "first", "cal_para_initial_first"),
    (r"\bprimary\b", "main", "cal_para_primary_main"),
    (r"\bsignificant\b", "substantial", "cal_para_significant_substantial"),
    (r"\brapidly\b", "quickly", "cal_para_rapidly_quickly"),
    (r"\bwhich is ([a-z]+ed)\b", r"\1", "cal_para_relclause_reduce"),
    (r"\bmore than (\d+)\b", r"over \1", "cal_para_morethan_over"),
    (r"\b(\d+)%\b", r"\1 percent", "cal_para_pct_word"),
)

_TEST_PARAPHRASE_SUBS: tuple[tuple[str, str, str], ...] = (
    (r"\bapproximately\b", "about", "test_para_approx_about"),
    (r"\bconsists of\b", "is composed of", "test_para_consists_composed"),
    (r"\bsubsequent to\b", "after", "test_para_subsequent_after"),
    (r"\bis used for\b", "is employed for", "test_para_used_employed"),
    (r"\bare used for\b", "are employed for", "test_para_are_used_employed"),
    (r"\bknown as\b", "termed", "test_para_known_termed"),
    (r"\blocated in\b", "based in", "test_para_located_based"),
    (r"\ballows\b", "permits", "test_para_allows_permits"),
    (r"\ballow\b", "permit", "test_para_allow_permit"),
    (r"\bproduces\b", "generates", "test_para_produces_generates"),
    (r"\bproduce\b", "generate", "test_para_produce_generate"),
    (r"\bcontains\b", "holds", "test_para_contains_holds"),
    (r"\btypically\b", "ordinarily", "test_para_typically_ordinarily"),
    (r"\bmainly\b", "principally", "test_para_mainly_principally"),
    (r"\bcommonly\b", "widely", "test_para_commonly_widely"),
    (r"\breduces\b", "lowers", "test_para_reduces_lowers"),
    (r"\bincreases\b", "raises", "test_para_increases_raises"),
    (r"\bbecause of\b", "on account of", "test_para_becauseof_onaccount"),
    (r"\bduring\b", "throughout", "test_para_during_throughout"),
    (r"\bemployed\b", "used", "test_para_employed_used"),
    (r"\bestablished\b", "founded", "test_para_established_founded"),
    (r"\bnumerous\b", "many", "test_para_numerous_many"),
    (r"\binitially\b", "originally", "test_para_initially_originally"),
    (r"\bthat are ([a-z]+ed)\b", r"\1", "test_para_relclause_are_reduce"),
    (r"\bmore than (\d+)\b", r"exceeding \1", "test_para_morethan_exceeding"),
    (r"\b(\d+)\s+percent\b", r"\1%", "test_para_word_pct"),
)

# Strictly disjoint polarity / antonym contradiction tables by split
_CAL_NEGATION_OPS: tuple[tuple[str, str, str], ...] = (
    (r"\bis\b(?!\s+not\b)", "is not", "cal_neg_is_not"),
    (r"\bwas\b(?!\s+not\b)", "was never", "cal_neg_was_never"),
    (r"\bmust\b(?!\s+not\b)", "must not", "cal_neg_must_not"),
    (r"\bincreased\b", "decreased", "cal_neg_inc_dec"),
    (r"\bdecreases\b", "increases", "cal_neg_decs_incs"),
    (r"\benabled\b", "disabled", "cal_neg_enabled_disabled"),
    (r"\bpublic\b", "private", "cal_neg_public_private"),
    (r"\binternal\b", "external", "cal_neg_internal_external"),
    (r"\bmandatory\b", "optional", "cal_neg_mandatory_optional"),
)

_TEST_NEGATION_OPS: tuple[tuple[str, str, str], ...] = (
    (r"\bare\b(?!\s+not\b)", "are not", "test_neg_are_not"),
    (r"\bwere\b(?!\s+not\b)", "were not", "test_neg_were_not"),
    (r"\bcan\b(?!\s+not\b)", "cannot", "test_neg_can_cannot"),
    (r"\bwill\b(?!\s+not\b)", "will not", "test_neg_will_not"),
    (r"\bhas\b(?!\s+not\b)", "has not", "test_neg_has_not"),
    (r"\ballows\b", "prohibits", "test_neg_allows_prohibits"),
    (r"\bpermitted\b", "prohibited", "test_neg_permitted_prohibited"),
    (r"\bincludes\b", "excludes", "test_neg_includes_excludes"),
    (r"\bmaximum\b", "minimum", "test_neg_max_min"),
    (r"\baccepted\b", "rejected", "test_neg_accepted_rejected"),
)

# Strictly disjoint high_overlap_neutral atomic templates by split
_CAL_HIGH_OVERLAP_NEUTRAL_TEMPLATES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "cal_honeut_cost_comparison_v1",
        "Adoption of {subject} alongside {key_term} reduced annual operating expenditures by 19 percent in regional utility benchmarks.",
        ("expenditures", "nineteen", "benchmarks"),
    ),
    (
        "cal_honeut_patent_filing_v1",
        "Commercial deployments of {subject} involving {key_term} were first standardized under a 2014 Zurich interoperability accord.",
        ("zurich", "interoperability", "accord"),
    ),
    (
        "cal_honeut_durability_trial_v1",
        "Independent stress testing showed that {subject} paired with {key_term} outperformed earlier Osaka prototypes over twelve-month cycles.",
        ("osaka", "prototypes", "outperformed"),
    ),
    (
        "cal_honeut_audit_schedule_v1",
        "Facilities relying on {subject} and {key_term} undergo biennial actuarial compliance reviews by Nordic insurers.",
        ("actuarial", "nordic", "insurers", "biennial"),
    ),
)

_TEST_HIGH_OVERLAP_NEUTRAL_TEMPLATES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "test_honeut_procurement_compact_v1",
        " Procurement of {subject} incorporating {key_term} expanded by 24 percent following a multilateral Geneva trade review.".strip(),
        ("multilateral", "geneva", "procurement"),
    ),
    (
        "test_honeut_staffing_impact_v1",
        "Integrating {subject} with {key_term} lowered quarterly maintenance overtime across partner depots in Montreal.",
        ("overtime", "depots", "montreal"),
    ),
    (
        "test_honeut_certification_panel_v1",
        "Field installations of {subject} utilizing {key_term} remain subject to annual telemetry certification in Helsinki.",
        ("helsinki", "telemetry", "installations"),
    ),
    (
        "test_honeut_licensing_waiver_v1",
        " Cross-border transfers of {subject} related to {key_term} qualify for reciprocal royalty waivers under Antwerp guidelines.".strip(),
        ("royalty", "waivers", "antwerp", "reciprocal"),
    ),
)

# Strictly disjoint extrinsic_hallucination standalone templates by split
_CAL_EXTRINSIC_TEMPLATES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "cal_extrinsic_archive_v1",
        "Archival microfiche dossiers documenting {topic} are preserved at the Uppsala Polytechnic Vault.",
        ("microfiche", "dossiers", "uppsala", "polytechnic", "vault"),
    ),
    (
        "cal_extrinsic_symposium_v1",
        "An annual winter symposium dedicated to {topic} has convened in Reykjavik since 2016.",
        ("symposium", "reykjavik", "winter", "convened"),
    ),
    (
        "cal_extrinsic_grant_v1",
        "Research benchmarks for {topic} received a 4.2 million euro endowment from the Lisbon Maritime Foundation.",
        ("endowment", "lisbon", "maritime", "euro"),
    ),
)

_TEST_EXTRINSIC_TEMPLATES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "test_extrinsic_museum_v1",
        "A permanent exhibition chronicling {topic} opened at the Antwerp Industrial Heritage Museum in 2018.",
        ("exhibition", "antwerp", "heritage", "museum", "chronicling"),
    ),
    (
        "test_extrinsic_curriculum_v1",
        "Graduate certification coursework on {topic} is coordinated jointly by the Tallinn Technical Directorate.",
        ("coursework", "tallinn", "directorate", "graduate"),
    ),
    (
        "test_extrinsic_monograph_v1",
        "A bilingual reference monograph analyzing {topic} was typeset by the Lausanne Academic Press.",
        ("monograph", "lausanne", "bilingual", "typeset"),
    ),
)

# Strictly disjoint quantifier_hedge_shift tables by split (case-sensitive; allows optional adjectives before plural nouns)
_CAL_QUANTIFIER_SHIFTS: tuple[tuple[str, str, str, str], ...] = (
    (r"\bSome\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"No \1", "contradiction", "cal_qshift_clash_CapSome_No"),
    (r"\bsome\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"none of the \1", "contradiction", "cal_qshift_clash_some_none"),
    (r"\boften\s+([a-z]{3,})\b", r"never \1", "contradiction", "cal_qshift_clash_often_never"),
    (r"\bfrequently\s+([a-z]{3,})\b", r"never under any circumstances \1", "contradiction", "cal_qshift_clash_freq_never"),
    (r"\bgenerally\s+([a-z]{3,})\b", r"never \1", "contradiction", "cal_qshift_clash_generally_never"),
    (r"\bAll\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"None of the \1", "contradiction", "cal_qshift_clash_CapAll_None"),
    (r"\ball\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"none of the \1", "contradiction", "cal_qshift_clash_all_none"),
    (r"\balways\s+([a-z]{3,})\b", r"never \1", "contradiction", "cal_qshift_clash_always_never"),
    (r"\bEach\s+([a-z]{3,})\b", r"No \1", "contradiction", "cal_qshift_clash_CapEach_No"),
    (r"\bprimarily\s+([a-z]{3,})\b", r"exclusively in 100 percent of cases \1", "neutral", "cal_qshift_up_primarily_100pct"),
)

_TEST_QUANTIFIER_SHIFTS: tuple[tuple[str, str, str, str], ...] = (
    (r"\bSeveral\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"Zero \1", "contradiction", "test_qshift_clash_CapSeveral_Zero"),
    (r"\bseveral\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"zero \1", "contradiction", "test_qshift_clash_several_zero"),
    (r"\bMany\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"Not a single one of the \1", "contradiction", "test_qshift_clash_CapMany_None"),
    (r"\bmany\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"none of the \1", "contradiction", "test_qshift_clash_many_none"),
    (r"\bMost\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"None of the \1", "contradiction", "test_qshift_clash_CapMost_None"),
    (r"\bmost\s+((?:[a-z-]+\s+){0,2}[a-z]{3,}s)\b", r"none of the \1", "contradiction", "test_qshift_clash_most_none"),
    (r"\bcommonly\s+([a-z]{3,})\b", r"never at any time \1", "contradiction", "test_qshift_clash_commonly_never"),
    (r"\btypically\s+([a-z]{3,})\b", r"never \1", "contradiction", "test_qshift_clash_typically_never"),
    (r"\busually\s+([a-z]{3,})\b", r"never \1", "contradiction", "test_qshift_clash_usually_never"),
    (r"\bnever\s+([a-z]{3,})\b", r"routinely and always \1", "contradiction", "test_qshift_clash_never_always"),
    (r"\bEvery\s+([a-z]{3,})\b", r"No \1", "contradiction", "test_qshift_clash_CapEvery_No"),
    (r"\bmainly\s+([a-z]{3,})\b", r"solely in 100 percent of instances \1", "neutral", "test_qshift_up_mainly_100pct"),
)


def is_clean_atomic_anchor(sentence: str, *, full_doc_text: str) -> bool:
    """Verify a candidate sentence is self-contained, single-clause-like, and intact in the source."""
    s = sentence.strip()
    if len(s) < 55 or len(s) > 225:
        return False
    if not s.endswith(".") or s.endswith(".."):
        return False
    if not s[0].isupper():
        return False

    words = s.split()
    if len(words) < 9 or len(words) > 35:
        return False

    # Reject sentences containing quotes, question/exclamation marks, colons, semicolons, code/math artifacts
    if any(ch in s for ch in ('"', "“", "”", "?", "!", ";", ":", "{", "}", "[", "]", "=", "\\", "|", "<", ">")):
        return False
    if "http://" in s or "https://" in s or "..." in s:
        return False

    low = s.casefold()
    if low.startswith(_DISALLOWED_LEADING_PREFIXES):
        return False
    if any(phrase in low for phrase in _DANGLING_INTERNAL_PHRASES):
        return False

    # Ensure sentence was not created by mid-sentence chunk slicing: check character preceding it in full_doc_text.
    pos = full_doc_text.find(s)
    if pos == -1:
        return False
    if pos > 0 and not full_doc_text[pos - 1].isspace():
        return False

    # Avoid heavy multi-clause compound sentences ("..., and ...", "..., whereas ...")
    if sum(low.count(conj) for conj in (", and ", ", but ", ", while ", ", whereas ", ", although ")) > 0:
        return False

    return True


def _extract_topic_noun_phrase(doc: SourceDocumentRecord) -> str:
    title = doc.source_title
    if title.startswith("Wikipedia: "):
        topic = title[len("Wikipedia: ") :].strip()
        topic = re.sub(r"\s*\([^)]*\)$", "", topic).strip()
        return topic
    if title.startswith("PEP "):
        parts = title.split(":", 1)
        return parts[0].strip() if len(parts[0]) >= 5 else title
    # Federal Register title: strip trailing "(FR ...)" and take concise topic
    cleaned = re.sub(r"\s*\(FR [^)]+\)$", "", title).strip()
    words = cleaned.split()
    return " ".join(words[:7]).rstrip(",;:")


def _make_direct_support(
    anchor: str,
    *,
    split: str,
) -> tuple[str, str, dict[str, Any]]:
    trimmed = _PARENTHETICAL_RE.sub("", anchor).strip()
    if split == "calibration":
        if trimmed != anchor and len(trimmed) >= 45:
            tpl_id = "cal_direct_parenthetical_trim_v1"
            hyp = trimmed
            orig_span, mut_span = anchor, trimmed
        else:
            tpl_id = "cal_direct_atomic_fact_v1"
            hyp = anchor
            orig_span, mut_span = anchor, anchor
    else:
        lead_match = _LEADING_YEAR_PP_RE.match(trimmed)
        if lead_match:
            year, rest = lead_match.group(1), lead_match.group(2).rstrip(".")
            hyp = f"{rest} in {year}."
            tpl_id = "test_direct_temporal_restatement_v1"
            orig_span, mut_span = anchor, hyp
        elif trimmed != anchor and len(trimmed) >= 45:
            tpl_id = "test_direct_parenthetical_trim_v1"
            hyp = trimmed
            orig_span, mut_span = anchor, trimmed
        else:
            tpl_id = "test_direct_verbatim_fact_v1"
            hyp = anchor
            orig_span, mut_span = anchor, anchor

    return (
        hyp,
        "programmatic_anchor_extraction",
        {
            "anchor_sentence": anchor,
            "base_claim": anchor,
            "template_id": tpl_id,
            "template_split_group": split,
            "operator_family": "direct_factual_extraction",
            "original_span": orig_span,
            "mutated_span": mut_span,
            "expected_label_shift": "entailment->entailment",
        },
    )


def _try_paraphrase_support(
    anchor: str,
    *,
    split: str,
) -> tuple[str, str, dict[str, Any]] | None:
    subs = _CAL_PARAPHRASE_SUBS if split == "calibration" else _TEST_PARAPHRASE_SUBS
    candidate = _PARENTHETICAL_RE.sub("", anchor).strip()
    applied_ids: list[str] = []
    orig_spans: list[str] = []
    mut_spans: list[str] = []

    if split == "calibration":
        m_lead = _LEADING_YEAR_PP_RE.match(candidate)
        if m_lead:
            yr, rest = m_lead.group(1), m_lead.group(2).rstrip(".")
            candidate = f"{rest} in {yr}."
            applied_ids.append("cal_para_postpose_year")
            orig_spans.append(f"In {yr},")
            mut_spans.append(f"in {yr}")
    else:
        m_trail = _TRAILING_YEAR_PP_RE.match(candidate)
        if m_trail and not candidate.startswith("In "):
            core, yr = m_trail.group(1), m_trail.group(2)
            # Only front if core starts with 'The ' so lowercasing 'The' -> 'the' is grammatical
            if core.startswith("The "):
                candidate = f"In {yr}, the {core[4:]}."
                applied_ids.append("test_para_prepose_year")
                orig_spans.append(f"in {yr}")
                mut_spans.append(f"In {yr},")

    for pattern, repl, tpl_id in subs:
        m = re.search(pattern, candidate)
        if m:
            before = m.group(0)
            updated = re.sub(pattern, repl, candidate, count=1)
            if normalize_text_for_dedup(updated) != normalize_text_for_dedup(candidate):
                after_m = re.sub(pattern, repl, before, count=1)
                candidate = updated
                applied_ids.append(tpl_id)
                orig_spans.append(before)
                mut_spans.append(after_m)
                if len(applied_ids) >= 2:
                    break

    if not applied_ids or normalize_text_for_dedup(candidate) == normalize_text_for_dedup(anchor):
        return None

    return (
        candidate,
        "programmatic_syntactic_lexical_paraphrase",
        {
            "anchor_sentence": anchor,
            "base_claim": anchor,
            "template_id": "+".join(applied_ids),
            "template_split_group": split,
            "operator_family": "meaning_preserving_paraphrase",
            "original_span": "; ".join(orig_spans),
            "mutated_span": "; ".join(mut_spans),
            "expected_label_shift": "entailment->entailment",
        },
    )


def _try_numeric_date_mismatch(
    anchor: str,
    *,
    premise: str,
    split: str,
) -> tuple[str, str, dict[str, Any]] | None:
    low = anchor.casefold()
    if any(h in low for h in _BOUND_HEDGES):
        return None

    # 1. Try 4-digit year perturbation first
    ym = _YEAR_RE.search(anchor)
    if ym:
        orig_year = int(ym.group(1))
        delta = -11 if split == "calibration" else -14
        if orig_year + delta < 1750:
            delta = 9 if split == "calibration" else 13
        new_year_str = str(orig_year + delta)
        if new_year_str not in premise:
            mutated = anchor[: ym.start(1)] + new_year_str + anchor[ym.end(1) :]
            tpl_id = "cal_num_year_shift_v1" if split == "calibration" else "test_num_year_shift_v1"
            return (
                mutated,
                "programmatic_numeric_date_perturbation",
                {
                    "anchor_sentence": anchor,
                    "base_claim": anchor,
                    "template_id": tpl_id,
                    "template_split_group": split,
                    "operator_family": "year_value_perturbation",
                    "original_span": str(orig_year),
                    "mutated_span": new_year_str,
                    "expected_label_shift": "entailment->contradiction",
                },
            )

    # 2. Try explicit unit/percentage quantity perturbation
    qm = _QUANTITY_RE.search(anchor)
    if qm:
        raw_num, unit = qm.group(1), qm.group(2)
        val = float(raw_num)
        if val <= 0:
            return None
        if unit in ("%", "percent"):
            if val >= 100.0:
                return None
            new_val = 84 if val < 45 else 17 if split == "calibration" else (79 if val < 45 else 13)
            new_num_str = str(new_val)
        elif "." in raw_num:
            mult = 3.0 if split == "calibration" else 4.0
            new_num_str = f"{val * mult:.1f}"
        else:
            ival = int(raw_num)
            new_ival = (ival * 3 + 7) if split == "calibration" else (ival * 4 + 5)
            new_num_str = str(new_ival)

        if re.search(rf"\b{re.escape(new_num_str)}\b", premise):
            return None

        mutated = anchor[: qm.start(1)] + new_num_str + anchor[qm.end(1) :]
        tpl_id = (
            "cal_num_quantity_perturbation_v1"
            if split == "calibration"
            else "test_num_quantity_perturbation_v1"
        )
        return (
            mutated,
            "programmatic_numeric_date_perturbation",
            {
                "anchor_sentence": anchor,
                "base_claim": anchor,
                "template_id": tpl_id,
                "template_split_group": split,
                "operator_family": "quantity_value_perturbation",
                "original_span": f"{raw_num} {unit}",
                "mutated_span": f"{new_num_str} {unit}",
                "expected_label_shift": "entailment->contradiction",
            },
        )

    # 3. Try spelled-out cardinal number words ("two".."ten" followed by a plural noun)
    word_pairs = (
        _CARDINAL_WORD_NUMS_CAL if split == "calibration" else _CARDINAL_WORD_NUMS_TEST
    )
    for orig_word, repl_word in word_pairs:
        wm = re.search(rf"\b({orig_word})\s+([a-z]{{4,}}s)\b", anchor)
        if wm and not re.search(rf"\b{re.escape(repl_word)}\b", premise, flags=re.IGNORECASE):
            mutated = anchor[: wm.start(1)] + repl_word + anchor[wm.end(1) :]
            tpl_id = (
                f"cal_num_word_{orig_word}_{repl_word}"
                if split == "calibration"
                else f"test_num_word_{orig_word}_{repl_word}"
            )
            return (
                mutated,
                "programmatic_numeric_date_perturbation",
                {
                    "anchor_sentence": anchor,
                    "base_claim": anchor,
                    "template_id": tpl_id,
                    "template_split_group": split,
                    "operator_family": "cardinal_word_perturbation",
                    "original_span": wm.group(0),
                    "mutated_span": f"{repl_word} {wm.group(2)}",
                    "expected_label_shift": "entailment->contradiction",
                },
            )

    return None


def _try_entity_negation_mismatch(
    anchor: str,
    *,
    premise: str,
    split: str,
) -> tuple[str, str, dict[str, Any]] | None:
    low = anchor.casefold()
    # Prevent subcontrary trap ("Some X are Y" -> "Some X are not Y" is neutral, not contradiction!)
    if any(tok in low for tok in _EXISTENTIAL_OR_HEDGE_TOKENS):
        return None

    ops = _CAL_NEGATION_OPS if split == "calibration" else _TEST_NEGATION_OPS
    for pattern, repl, tpl_id in ops:
        m = re.search(pattern, anchor)
        if not m:
            continue
        orig_tok = m.group(0)
        # If flipping to an antonym word (no "not"/"never"/"cannot"), ensure the antonym isn't elsewhere in premise.
        if "not" not in repl and "never" not in repl:
            if re.search(rf"\b{re.escape(repl)}\b", premise, flags=re.IGNORECASE):
                continue
        mutated = anchor[: m.start()] + repl + anchor[m.end() :]
        if normalize_text_for_dedup(mutated) != normalize_text_for_dedup(anchor):
            return (
                mutated,
                "programmatic_polarity_antonym_inversion",
                {
                    "anchor_sentence": anchor,
                    "base_claim": anchor,
                    "template_id": tpl_id,
                    "template_split_group": split,
                    "operator_family": "predicate_polarity_inversion",
                    "original_span": orig_tok,
                    "mutated_span": repl,
                    "expected_label_shift": "entailment->contradiction",
                },
            )
    return None


_VERB_SPLIT_RE = re.compile(
    r"\b(?:is|are|was|were|has|have|had|can|may|must|will|requires|require|"
    r"uses|use|provides|provide|allows|allow|produces|produce|contains|contain|"
    r"operates|operate|stores|store|treated|treats|combines|combine|reduces|reduce|"
    r"increases|increase|supports|support)\b"
)


_DISALLOWED_SUBJECT_STARTS: tuple[str, ...] = (
    "if ", "when ", "while ", "under ", "after ", "before ", "during ",
    "because ", "although ", "though ", "since ", "until ", "unless ",
    "in ", "on ", "at ", "for ", "by ", "with ", "from ", "to ", "as ",
    "through ", "within ", "without ", "upon ", "according ",
)


def _extract_subject_and_key_term(anchor: str) -> tuple[str, str] | None:
    """Extract a concrete subject phrase and distinct predicate noun term from an anchor sentence."""
    cleaned = _LEADING_YEAR_PP_RE.sub(r"\2", anchor).rstrip(".").strip()
    if cleaned.casefold().startswith(_DISALLOWED_SUBJECT_STARTS) or "," in cleaned[:45]:
        return None
    m = _VERB_SPLIT_RE.search(cleaned)
    if not m or m.start() < 5:
        return None
    raw_subj = cleaned[: m.start()].strip(" ,")
    raw_pred = cleaned[m.end() :].strip(" ,")
    subj_words = raw_subj.split()
    if not (2 <= len(subj_words) <= 6):
        return None
    if subj_words[0] in ("The", "A", "An"):
        subj_phrase = "the " + " ".join(subj_words[1:]) if subj_words[0] == "The" else raw_subj.lower()
    else:
        subj_phrase = raw_subj

    # Find a substantive multi-letter noun/phrase from predicate
    pred_candidates = [
        w.strip(".,()")
        for w in raw_pred.split()
        if len(w.strip(".,()")) >= 5 and w.strip(".,()").isalpha()
        and w.casefold() not in {"order", "prior", "under", "after", "before", "during", "between", "within", "without", "through", "throughout"}
    ]
    if len(pred_candidates) < 2:
        return None
    key_term = f"{pred_candidates[-2]} {pred_candidates[-1]}".lower()
    if key_term in subj_phrase.casefold():
        return None
    return subj_phrase, key_term


def _try_high_overlap_neutral(
    anchor: str,
    *,
    premise: str,
    doc_text_lower: str,
    split: str,
    rng: random.Random,
) -> tuple[str, str, dict[str, Any]] | None:
    prem_padded = f" {premise.casefold()} "
    if any(marker in prem_padded for marker in _EXCLUSIVITY_MARKERS):
        return None

    extracted = _extract_subject_and_key_term(anchor)
    if extracted is None:
        return None
    subject_phrase, key_term = extracted

    templates = (
        list(_CAL_HIGH_OVERLAP_NEUTRAL_TEMPLATES)
        if split == "calibration"
        else list(_TEST_HIGH_OVERLAP_NEUTRAL_TEMPLATES)
    )
    rng.shuffle(templates)

    for tpl_id, fmt, guard_tokens in templates:
        if any(tok in doc_text_lower for tok in guard_tokens):
            continue
        mutated = fmt.format(subject=subject_phrase, key_term=key_term)
        return (
            mutated,
            "programmatic_high_overlap_unverified_modifier",
            {
                "anchor_sentence": anchor,
                "base_claim": anchor,
                "template_id": tpl_id,
                "template_split_group": split,
                "operator_family": "unverified_high_overlap_elaboration",
                "original_span": f"{subject_phrase} ... {key_term}",
                "mutated_span": mutated,
                "expected_label_shift": "entailment->neutral",
            },
        )
    return None


def _try_extrinsic_hallucination(
    anchor: str,
    *,
    premise: str,
    doc: SourceDocumentRecord,
    doc_text_lower: str,
    split: str,
    rng: random.Random,
) -> tuple[str, str, dict[str, Any]] | None:
    prem_padded = f" {premise.casefold()} "
    if any(marker in prem_padded for marker in _EXCLUSIVITY_MARKERS):
        return None

    topic = _extract_topic_noun_phrase(doc)
    if len(topic) < 3 or len(topic) > 65:
        return None

    templates = (
        list(_CAL_EXTRINSIC_TEMPLATES)
        if split == "calibration"
        else list(_TEST_EXTRINSIC_TEMPLATES)
    )
    rng.shuffle(templates)
    for tpl_id, fmt, guard_tokens in templates:
        if any(tok in doc_text_lower for tok in guard_tokens):
            continue
        mutated = fmt.format(topic=topic)
        return (
            mutated,
            "programmatic_cross_domain_extrinsic_injection",
            {
                "anchor_sentence": anchor,
                "base_claim": anchor,
                "template_id": tpl_id,
                "template_split_group": split,
                "operator_family": "orthogonal_extrinsic_claim",
                "original_span": topic,
                "mutated_span": mutated,
                "expected_label_shift": "entailment->neutral",
            },
        )
    return None


def _try_quantifier_hedge_shift(
    anchor: str,
    *,
    premise: str,
    split: str,
) -> tuple[str, str, str, dict[str, Any]] | None:
    prem_low = premise.casefold()
    if any(exc in prem_low for exc in _EXCEPTION_MARKERS):
        return None
    if "(" in anchor or ")" in anchor:
        return None

    shifts = _CAL_QUANTIFIER_SHIFTS if split == "calibration" else _TEST_QUANTIFIER_SHIFTS
    for pattern, repl, target_label, tpl_id in shifts:
        m = re.search(pattern, anchor)
        if not m:
            continue
        orig_tok = m.group(0)
        expanded_repl = m.expand(repl)
        mutated = anchor[: m.start()] + expanded_repl + anchor[m.end() :]
        if normalize_text_for_dedup(mutated) == normalize_text_for_dedup(anchor):
            continue
        return (
            mutated,
            target_label,
            "programmatic_quantifier_modality_shift",
            {
                "anchor_sentence": anchor,
                "base_claim": anchor,
                "template_id": tpl_id,
                "template_split_group": split,
                "operator_family": "quantifier_or_modality_shift",
                "original_span": orig_tok,
                "mutated_span": expanded_repl,
                "expected_label_shift": f"entailment->{target_label}",
            },
        )
    return None


def generate_programmatic_candidates(
    documents: Sequence[SourceDocumentRecord],
    *,
    factory_config: Mapping[str, Any],
) -> list[ProgrammaticCandidate]:
    """Deterministically generate balanced programmatic candidates across all 7 categories."""
    seed = int(factory_config["deterministic_seed"])
    rng = random.Random(seed)
    chunk_cfg = factory_config["chunking"]
    chunker = TextChunker(
        chunk_size=int(chunk_cfg["chunk_size"]),
        chunk_overlap=int(chunk_cfg["chunk_overlap"]),
    )
    max_chunks = int(chunk_cfg["max_chunks_per_document"])

    candidates: list[ProgrammaticCandidate] = []
    seen_pairs_by_split: dict[str, set[tuple[str, str]]] = {
        "calibration": set(),
        "held_out_test": set(),
    }
    seen_hyps_by_split: dict[str, set[str]] = {
        "calibration": set(),
        "held_out_test": set(),
    }
    counter_by_split: dict[str, int] = {"calibration": 0, "held_out_test": 0}

    def _register(
        *,
        doc: SourceDocumentRecord,
        chunk_idx: int,
        premise: str,
        hypothesis: str,
        gold_label: str,
        category: str,
        method: str,
        meta: dict[str, Any],
    ) -> None:
        sp = doc.split
        norm_p = normalize_text_for_dedup(premise)
        norm_h = normalize_text_for_dedup(hypothesis)
        if (norm_p, norm_h) in seen_pairs_by_split[sp] or norm_h in seen_hyps_by_split[sp]:
            return
        seen_pairs_by_split[sp].add((norm_p, norm_h))
        seen_hyps_by_split[sp].add(norm_h)
        counter_by_split[sp] += 1
        sp_tag = "cal" if sp == "calibration" else "test"
        ex_id = f"vdsyn_{sp_tag}_{counter_by_split[sp]:05d}"
        candidates.append(
            ProgrammaticCandidate(
                example_id=ex_id,
                source=doc,
                chunk_index=chunk_idx,
                premise=premise,
                hypothesis=hypothesis,
                gold_label=gold_label,
                category=category,
                generation_method=method,
                transformation_metadata=meta,
            )
        )

    for doc in sorted(documents, key=lambda d: (d.split, d.source_id)):
        doc_low = doc.text.casefold()
        chunks = chunker.chunk_text(
            source_type="synthetic_source",
            source_id=doc.source_id,
            text=doc.text,
        )[:max_chunks]

        extrinsic_count_for_doc = 0
        doc_cat_counts: dict[str, int] = {}

        for chunk in chunks:
            premise = chunk.text
            if len(premise) < 180:
                continue
            anchors = [
                s.text
                for s in split_sentences(premise)
                if is_clean_atomic_anchor(s.text, full_doc_text=doc.text)
            ]
            if not anchors:
                continue

            # Cap per-chunk and high-volume per-doc categories for balanced 7-category coverage.
            used_cats_in_chunk: set[str] = set()
            for anchor in anchors[:5]:
                if (
                    "direct_support" not in used_cats_in_chunk
                    and doc_cat_counts.get("direct_support", 0) < 4
                ):
                    hyp, meth, meta = _make_direct_support(anchor, split=doc.split)
                    _register(
                        doc=doc,
                        chunk_idx=chunk.chunk_index,
                        premise=premise,
                        hypothesis=hyp,
                        gold_label="entailment",
                        category="direct_support",
                        method=meth,
                        meta=meta,
                    )
                    used_cats_in_chunk.add("direct_support")
                    doc_cat_counts["direct_support"] = doc_cat_counts.get("direct_support", 0) + 1

                if "paraphrase_support" not in used_cats_in_chunk:
                    para = _try_paraphrase_support(anchor, split=doc.split)
                    if para is not None:
                        hyp, meth, meta = para
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label="entailment",
                            category="paraphrase_support",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("paraphrase_support")

                if "numeric_date_mismatch" not in used_cats_in_chunk:
                    num_res = _try_numeric_date_mismatch(
                        anchor, premise=premise, split=doc.split
                    )
                    if num_res is not None:
                        hyp, meth, meta = num_res
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label="contradiction",
                            category="numeric_date_mismatch",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("numeric_date_mismatch")

                if (
                    "entity_negation_mismatch" not in used_cats_in_chunk
                    and doc_cat_counts.get("entity_negation_mismatch", 0) < 4
                ):
                    neg_res = _try_entity_negation_mismatch(
                        anchor, premise=premise, split=doc.split
                    )
                    if neg_res is not None:
                        hyp, meth, meta = neg_res
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label="contradiction",
                            category="entity_negation_mismatch",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("entity_negation_mismatch")
                        doc_cat_counts["entity_negation_mismatch"] = (
                            doc_cat_counts.get("entity_negation_mismatch", 0) + 1
                        )

                if (
                    "high_overlap_neutral" not in used_cats_in_chunk
                    and doc_cat_counts.get("high_overlap_neutral", 0) < 4
                ):
                    ho_res = _try_high_overlap_neutral(
                        anchor,
                        premise=premise,
                        doc_text_lower=doc_low,
                        split=doc.split,
                        rng=rng,
                    )
                    if ho_res is not None:
                        hyp, meth, meta = ho_res
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label="neutral",
                            category="high_overlap_neutral",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("high_overlap_neutral")
                        doc_cat_counts["high_overlap_neutral"] = (
                            doc_cat_counts.get("high_overlap_neutral", 0) + 1
                        )

                if "quantifier_hedge_shift" not in used_cats_in_chunk:
                    q_res = _try_quantifier_hedge_shift(
                        anchor, premise=premise, split=doc.split
                    )
                    if q_res is not None:
                        hyp, q_lbl, meth, meta = q_res
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label=q_lbl,
                            category="quantifier_hedge_shift",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("quantifier_hedge_shift")

                if (
                    extrinsic_count_for_doc < 2
                    and "extrinsic_hallucination" not in used_cats_in_chunk
                ):
                    ext_res = _try_extrinsic_hallucination(
                        anchor,
                        premise=premise,
                        doc=doc,
                        doc_text_lower=doc_low,
                        split=doc.split,
                        rng=rng,
                    )
                    if ext_res is not None:
                        hyp, meth, meta = ext_res
                        _register(
                            doc=doc,
                            chunk_idx=chunk.chunk_index,
                            premise=premise,
                            hypothesis=hyp,
                            gold_label="neutral",
                            category="extrinsic_hallucination",
                            method=meth,
                            meta=meta,
                        )
                        used_cats_in_chunk.add("extrinsic_hallucination")
                        extrinsic_count_for_doc += 1

    return candidates
