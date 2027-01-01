"""Regression tests for deterministic arithmetic operand binding and date safety."""

from __future__ import annotations

import pytest

from app.schemas.verification import EvidenceItem, NLIResult, NLIScores, Verdict
from app.services.claim_reasoning import (
    _nonidentifier,
    entailment_guard,
    evaluate_arithmetic_claim,
    extract_quantities,
)
from app.services.vector_store import RetrievedPassage
from app.services.verdict_aggregation import ReasonCode
from app.services.verification_pipeline import VerificationPipelineService


# ---------------------------------------------------------------------------
# 1. Exact KR-N2 regression
# ---------------------------------------------------------------------------

def test_kr_n2_exact_case_abstains() -> None:
    """KR-N2 must never bind date day '1' or site count 'three' against 642."""
    claim = (
        "Across Kestrel Robotics' three operating sites as of January 1, 2026, "
        "more than 70% of the company's 642 active personnel are based at the "
        "Portland headquarters."
    )
    evidence = (
        "As of January 1, 2026, the company employs 642 active personnel across "
        "three operating sites: 418 at the Portland headquarters, 156 at the "
        "Austin Robotics Lab, and 68 at the Munich Field Office."
    )
    assert evaluate_arithmetic_claim(claim, [("win_kr_n2", evidence)]) is None


# ---------------------------------------------------------------------------
# 2-5. Calendar date formats are excluded from arithmetic operands
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        # Month-name dates
        (
            "As of January 1, 2026, more than 70% of 642 employees are remote.",
            "On January 1, 2026, there were 642 employees.",
        ),
        (
            "On Jan. 15th, 2026, more than 100 units were shipped.",
            "On Jan. 15th, 2026, 100 units were shipped.",
        ),
        # Day-month-year dates
        (
            "On 14 July 2025, more than 200 items were audited.",
            "On 14 July 2025, 200 items were audited.",
        ),
        (
            "By 1 January, 2026, fewer than 50 orders remained.",
            "By 1 January, 2026, 50 orders remained.",
        ),
        # ISO dates
        (
            "Effective 2026-01-01, more than 10 servers were active.",
            "Effective 2026-01-01, 10 servers were active.",
        ),
        # Numeric dates
        (
            "On 01/14/2026, more than 500 tickets were closed.",
            "On 01/14/2026, 500 tickets were closed.",
        ),
        (
            "As of 14-01-2026, less than 25% of 80 systems failed.",
            "As of 14-01-2026, 80 systems were running.",
        ),
    ],
)
def test_date_components_never_become_operands(claim: str, evidence: str) -> None:
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


@pytest.mark.parametrize(
    ("text", "expected_values"),
    [
        ("January 1, 2026", []),
        ("14 July 2025", []),
        ("2026-01-01", []),
        ("01/14/2026", []),
        ("From January 1, 2026 to 14 July 2025", []),
        ("Between 2026-01-01 and 01/14/2026, 42 units passed.", [42.0]),
        ("50 units on January 1, 2026", [50.0]),
        ("On 2026-01-01, 30 days elapsed before 60 days.", [30.0, 60.0]),
        ("14 July 2025 report: $1.18/kg", [1.18]),
    ],
)
def test_nonidentifier_excludes_dates_but_preserves_adjacent_quantities(
    text: str,
    expected_values: list[float],
) -> None:
    qs = _nonidentifier(extract_quantities(text), text)
    assert [q.value for q in qs] == expected_values


# ---------------------------------------------------------------------------
# 6-7. Multiple dates and legitimate quantities adjacent to dates
# ---------------------------------------------------------------------------

def test_valid_comparison_with_multiple_dates_still_works() -> None:
    claim = (
        "Between January 1, 2026 and 14 July 2025, 30 days is less than 60 days."
    )
    evidence = "The period spanned January 1, 2026 to 14 July 2025: 30 days vs 60 days."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.kind == "comparison"
    assert finding.expression == "30.0 < 60.0"


def test_legitimate_quantity_adjacent_to_date_is_evaluated() -> None:
    claim = "On 2026-01-01, $1.18/kg is higher than $1.04/kg on 01/14/2026."
    evidence = "Prices were $1.18/kg on 2026-01-01 and $1.04/kg on 01/14/2026."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.expression == "1.18 > 1.04"


# ---------------------------------------------------------------------------
# 8. Percentage-of-whole expressions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        (
            "More than 70% of 642 employees work at the headquarters.",
            "642 employees work at the company, with 418 at headquarters.",
        ),
        (
            "Across 3 sites, more than 70% of 642 employees work in Portland.",
            "Across 3 sites, 642 employees work at the company.",
        ),
        (
            "Less than 25 percent of the 200 items were defective.",
            "Out of 200 items, 40 were defective.",
        ),
        (
            "50% of teams reported more than 70% of 642 staff present.",
            "50% of teams reported 642 staff present.",
        ),
    ],
)
def test_percentage_of_whole_abstains_from_binary_comparison(
    claim: str,
    evidence: str,
) -> None:
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


# ---------------------------------------------------------------------------
# 9-10. Valid direct and unit-aware comparisons
# ---------------------------------------------------------------------------

def test_valid_currency_per_unit_comparison() -> None:
    claim = "$1.18/kg is higher than $1.04/kg."
    evidence = "Bio-recycled TPA is $1.18/kg compared to $1.04/kg for virgin TPA."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.kind == "comparison"
    assert finding.expression == "1.18 > 1.04"


def test_valid_currency_per_unit_contradiction_sb_c4() -> None:
    claim = (
        "The projected minimum selling price of bio-recycled TPA ($1.18/kg) "
        "is lower than the Q1 2026 price of virgin petroleum-derived TPA ($1.04/kg)."
    )
    evidence = (
        "The projected minimum selling price (MSP) of bio-recycled TPA is "
        "$1.18/kg, compared to $1.04/kg for virgin petroleum-derived TPA in Q1 2026."
    )
    finding = evaluate_arithmetic_claim(claim, [("w_sb_c4", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.CONTRADICTED
    assert finding.kind == "comparison"
    assert finding.expression == "1.18 < 1.04"
    assert finding.window_id == "w_sb_c4"


def test_valid_plain_duration_comparison() -> None:
    claim = "30 days is less than 60 days."
    evidence = "Option A takes 30 days and Option B takes 60 days."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.expression == "30.0 < 60.0"


def test_unit_mismatch_abstains_without_skipping() -> None:
    claim = "Three widgets cost more than $50, or 1 widget."
    evidence = "3 widgets, $50, and 1 widget are listed."
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


def test_percentage_direct_comparison_still_works() -> None:
    claim = "75% is greater than 60%."
    evidence = "Actual share was 75% versus target 60%."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.expression == "75.0 > 60.0"


# ---------------------------------------------------------------------------
# 11-12. Unrelated numbers and ambiguous arithmetic
# ---------------------------------------------------------------------------

def test_unrelated_numbers_separated_by_clause_boundary_abstain() -> None:
    claim = "At site 3, more than 10 employees joined."
    evidence = "At site 3, 10 employees joined."
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


def test_difference_expression_abstains() -> None:
    claim = "Temperature was 18.0 °C higher than the 20.0 °C baseline."
    evidence = "Temperature was 38.0 °C, 18.0 °C higher than 20.0 °C."
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


def test_ungrounded_operands_abstain() -> None:
    claim = "$1.18/kg is higher than $1.04/kg."
    evidence = "Only $1.18/kg appears in this window."
    assert evaluate_arithmetic_claim(claim, [("w1", evidence)]) is None


def test_empty_windows_abstain() -> None:
    assert evaluate_arithmetic_claim("30 days is less than 60 days.", []) is None


# ---------------------------------------------------------------------------
# 13. Existing multiplier and equation arithmetic behavior
# ---------------------------------------------------------------------------

def test_multiplier_arithmetic_preserved() -> None:
    claim = "Revenue of $100 million is more than 3 times profit of $20 million."
    evidence = "Revenue was $100 million and profit was $20 million."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.kind == "multiplier"


def test_equation_subtraction_preserved() -> None:
    claim = "Revenue of 100 minus costs of 40 equals 60."
    evidence = "Revenue 100, costs 40, net 60."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.SUPPORTED
    assert finding.kind == "equation"


def test_equation_contradiction_preserved() -> None:
    claim = "Revenue of 100 minus costs of 40 equals 50."
    evidence = "Revenue 100, costs 40, net 50."
    finding = evaluate_arithmetic_claim(claim, [("w1", evidence)])
    assert finding is not None
    assert finding.verdict is Verdict.CONTRADICTED
    assert finding.kind == "equation"


# ---------------------------------------------------------------------------
# 14. Independent NLI verification when arithmetic returns None
# ---------------------------------------------------------------------------

def test_nli_remains_operational_when_arithmetic_abstains() -> None:
    """When arithmetic returns None on KR-N2, NLI decides independently."""
    claim = (
        "Across Kestrel Robotics' three operating sites as of January 1, 2026, "
        "more than 70% of the company's 642 active personnel are based at the "
        "Portland headquarters."
    )
    passage = RetrievedPassage(
        text=(
            "As of January 1, 2026, the company employs 642 active personnel "
            "across three operating sites: 418 at the Portland headquarters, "
            "156 at the Austin Robotics Lab, and 68 at the Munich Field Office."
        ),
        source_type="pdf",
        source_id="47b45bd0-2f90-4a4a-8406-62268b7bff56",
        chunk_index=0,
        score=0.95,
        locator_type="page",
        locator={"page_number": 1},
    )
    item = EvidenceItem.from_retrieved_passage(passage)

    # Confirm arithmetic abstains on this exact pair.
    assert evaluate_arithmetic_claim(claim, [("win1", passage.text)]) is None

    # Confirm entailment_guard still runs independently (70% is ungrounded).
    guard = entailment_guard(claim, passage.text)
    assert guard.trusted is False
    assert guard.reason_code == "NUMERIC_QUANTITY_NOT_IN_EVIDENCE"

    # Confirm NLI contradiction still passes through when arithmetic abstains.
    class _FakeRetrievalService:
        def retrieve(
            self,
            query: str,
            top_k: int | None = None,
            source_type: str | None = None,
            source_id: str | None = None,
            document_id: str | None = None,
        ) -> list[RetrievedPassage]:
            return [passage]

    class _FakeNLI:
        model_id = "fake-nli"
        model_revision = "test"

        def evaluate(
            self,
            claim_text: str,
            evidence: tuple[EvidenceItem, ...],
        ) -> tuple[NLIResult, ...]:
            return tuple(
                NLIResult(
                    evidence_id=evidence_item.evidence_id,
                    scores=NLIScores(
                        contradiction=0.92,
                        entailment=0.03,
                        neutral=0.05,
                    ),
                    predicted_label=NLIScores(
                        contradiction=0.92,
                        entailment=0.03,
                        neutral=0.05,
                    ).predicted_label(),
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                )
                for evidence_item in evidence
            )

    pipeline = VerificationPipelineService(
        retrieval_service=_FakeRetrievalService(),  # type: ignore[arg-type]
        nli_provider=_FakeNLI(),
    )
    response = pipeline.verify_text(claim)
    ac = response.claims[0].atomic_claims[0]
    assert ac.verdict is Verdict.CONTRADICTED
    assert ac.reason_code is ReasonCode.CONTRADICTED_BY_EVIDENCE


# ---------------------------------------------------------------------------
# 15. E2-D1.1 compact calendar dates without space after comma
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected_values", "expected_years"),
    [
        ("February 28,2026", [], [2026]),
        ("December 31,2025", [], [2025]),
        ("28 February,2026", [], [2026]),
        ("As of December 31,2025, revenue was $500 million.", [500_000_000.0], [2025]),
        ("As of February 28,2026: $1,234.5 million", [1_234_500_000.0], [2026]),
        (
            "$500 million on December 31,2025 and $400 million on February 28,2026.",
            [500_000_000.0, 400_000_000.0],
            [2025, 2026],
        ),
        (
            "Total was $1,234,567.89 on February 28,2026.",
            [1_234_567.89],
            [2026],
        ),
    ],
)
def test_e2d11_compact_dates_excluded_from_quantities_preserving_adjacent_values(
    text: str,
    expected_values: list[float],
    expected_years: list[int],
) -> None:
    from app.services.claim_reasoning import (
        _date_spans,
        _extract_reporting_years,
        _split_clauses_preserving_dates,
    )

    assert _date_spans(text)
    qs = _nonidentifier(extract_quantities(text), text)
    assert [q.value for q in qs] == expected_values
    assert sorted(_extract_reporting_years(text)) == expected_years
    # Ensure clause splitting does not sever a compact date.
    clauses = _split_clauses_preserving_dates(text)
    assert all(not c.strip().startswith("202") for c in clauses)


def test_e2d11_compact_date_does_not_fuse_in_qty_re_or_break_entailment() -> None:
    raw = extract_quantities("February 28,2026")
    assert [q.value for q in raw] == [28.0, 2026.0]
    raw_dec = extract_quantities("December 31,2025")
    assert [q.value for q in raw_dec] == [31.0, 2025.0]
    assert entailment_guard(
        "Revenue was $500 million on February 28,2026.",
        "Revenue was $500 million on February 28, 2026.",
    ).trusted is True
    assert evaluate_arithmetic_claim(
        "On December 31,2025, more than 70% of 642 items passed.",
        [("w1", "On December 31, 2025, 642 items were tested.")],
    ) is None


# ---------------------------------------------------------------------------
# 16. E2-D2 precision-aware rounding equivalence boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a_text", "b_text", "expected"),
    [
        # Required examples
        ("$5.00B", "$4,999M", True),
        ("$1.48B", "$1,477M", True),
        # Exact closed half-step boundaries for $5.00B (step=$10M, half=$5M)
        ("$5.00B", "$4,995M", True),
        ("$5.00B", "$5,005M", True),
        ("$5.00B", "$4,994M", False),
        ("$5.00B", "$5,006M", False),
        ("$5.00B", "$4,994.999999M", False),
        # Exact closed half-step boundaries for $1.48B (step=$10M, half=$5M)
        ("$1.48B", "$1,475M", True),
        ("$1.48B", "$1,485M", True),
        ("$1.48B", "$1,474M", False),
        ("$1.48B", "$1,486M", False),
        # Same precision must NEVER be treated as rounding-equivalent
        ("$5.00B", "$4.99B", False),
        ("$500M", "$499M", False),
        ("500", "499", False),
        ("$1.18/kg", "$1.17/kg", False),
        # Exact match preserved
        ("$5.00B", "$5,000M", True),
        # Different decimals at same scale
        ("$5.0 million", "$4.95 million", True),
        ("$5.0 million", "$4.94 million", False),
        ("62%", "62.4%", True),
        ("62%", "62.6%", False),
        # Unit mismatch rejected
        ("$5.00B", "4,999%", False),
        # Scale normalization for large unscaled table cell (>= 100) vs small count (< 100)
        ("$5.00B", "4,999", True),
        ("$5.00B", "4,994", False),
        ("$5.00B", "4.996", False),
        # Zero safety
        ("$0.0B", "$4M", False),
    ],
)
def test_e2d2_rounding_equivalence_boundaries(
    a_text: str,
    b_text: str,
    expected: bool,
) -> None:
    from app.services.claim_reasoning import _values_rounding_equivalent

    qa = extract_quantities(a_text)[0]
    qb = extract_quantities(b_text)[0]
    assert _values_rounding_equivalent(qa, qb) is expected
    assert _values_rounding_equivalent(qb, qa) is expected


def test_e2d2_rounding_equivalence_sign_safety_and_strict_values_match() -> None:
    from decimal import Decimal
    from app.services.claim_reasoning import (
        Quantity,
        _values_match,
        _values_rounding_equivalent,
    )

    pos = Quantity(5e9, "$", True, 0, 6, 2, 1e7, Decimal("5000000000"), Decimal("10000000"))
    neg = Quantity(-4.999e9, "$", True, 0, 8, 0, 1e6, Decimal("-4999000000"), Decimal("1000000"))
    assert _values_rounding_equivalent(pos, neg) is False

    # _values_match and entailment_guard remain strictly exact (no rounding side effect).
    qa = extract_quantities("$5.00B")[0]
    qb = extract_quantities("$4,999M")[0]
    assert _values_match(qa, qb) is False
    assert entailment_guard("Dividends were $5.00B.", "Dividends were $4,999M.").trusted is False


# ---------------------------------------------------------------------------
# E2-D3-B.1: Metric-scoped directional entailment protection
# ---------------------------------------------------------------------------

_RW_TXN_06_CLAIM = (
    "Texas Instruments' capital expenditures increased in 2025 compared with 2024."
)
_RW_TXN_06_EV4 = (
    "Short-term investments provided cash proceeds of $2.78 billion in 2025 "
    "compared with $1.47 billion in 2024. We are nearing the end of our six-year "
    "elevated capital expenditures cycle, and consistent"
)


def test_e2d3b1_rw_txn_06_ev4_withheld_and_raw_nli_preserved() -> None:
    from app.schemas.verification import EvidenceItem, NLILabel, NLIResult, NLIScores, Verdict
    from app.services.vector_store import RetrievedPassage
    from app.services.verdict_aggregation import ReasonCode, experimental_m16_aggregation_policy
    from app.services.verification_pipeline import VerificationPipelineService

    res = entailment_guard(_RW_TXN_06_CLAIM, _RW_TXN_06_EV4)
    assert res.trusted is False
    assert res.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # Full pipeline check with deterministic fake NLI returning exact saved EV 4 scores:
    # raw NLI label/scores stay untouched while verdict safely abstains.
    class _Ret:
        def retrieve(self, **_kw):
            return [
                RetrievedPassage(
                    text=_RW_TXN_06_EV4,
                    source_type="pdf",
                    source_id="c727eb91-525e-5894-857c-81a4671eb089",
                    chunk_index=140,
                    score=0.90,
                    locator_type="pdf_page",
                    locator={"page_number": 28},
                )
            ]

    class _NLI:
        model_id = "test-nli"
        model_revision = "rev-test"

        def evaluate(self, claim_text: str, evidence):
            return tuple(
                NLIResult(
                    evidence_id=item.evidence_id,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    predicted_label=NLILabel.ENTAILMENT,
                    scores=NLIScores(
                        entailment=0.894545752565471,
                        contradiction=0.011076067823219567,
                        neutral=0.09437817961130952,
                    ),
                )
                for item in evidence
            )

    svc = VerificationPipelineService(retrieval_service=_Ret(), nli_provider=_NLI())
    report = svc.verify_text(_RW_TXN_06_CLAIM, policy=experimental_m16_aggregation_policy())
    assert report.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = report.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.ENTAILMENT_NOT_TRUSTED
    assert len(atomic.evidence_items) == 1
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.ENTAILMENT
    assert abs(ev.nli_scores.entailment - 0.894545752565471) < 1e-9
    assert abs(ev.nli_scores.contradiction - 0.011076067823219567) < 1e-9
    assert abs(ev.nli_scores.neutral - 0.09437817961130952) < 1e-9
    assert ev.decisive is False
    assert ev.entailment_withheld_reason == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"


def test_e2d3b1_metric_mismatch_and_same_sentence_other_metric_cue() -> None:
    # Different clause in same sentence.
    r1 = entailment_guard(
        _RW_TXN_06_CLAIM,
        "Revenue increased in 2025 compared with 2024, while capital expenditures remained elevated.",
    )
    assert r1.trusted is False
    assert r1.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # Same sentence, coordinated with "and".
    r2 = entailment_guard(
        _RW_TXN_06_CLAIM,
        "Revenue increased in 2025 compared with 2024 and capital expenditures remained high.",
    )
    assert r2.trusted is False
    assert r2.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # Same single clause: directional cue "increase" is syntactically attached to "revenue",
    # NOT to "capital expenditures".
    r3 = entailment_guard(
        _RW_TXN_06_CLAIM,
        "An increase in revenue offset elevated capital expenditures in 2025 compared with 2024.",
    )
    assert r3.trusted is False
    assert r3.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"


@pytest.mark.parametrize("adj", ["elevated", "substantial", "significant", "high"])
def test_e2d3b1_magnitude_adjectives_cannot_entail_directional_claim(adj: str) -> None:
    res = entailment_guard(
        _RW_TXN_06_CLAIM,
        f"Capital expenditures were {adj} in 2025 compared with 2024.",
    )
    assert res.trusted is False
    assert res.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"


def test_e2d3b1_two_explicit_numbers_without_directional_language_withheld() -> None:
    res = entailment_guard(
        _RW_TXN_06_CLAIM,
        "Capital expenditures were $4.55 billion in 2025 compared with $4.82 billion in 2024.",
    )
    assert res.trusted is False
    assert res.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"


def test_e2d3b1_opposite_and_negated_directional_language() -> None:
    from app.services.claim_reasoning import _extract_directional_claim

    # Opposite direction for the same metric must withhold entailment (not contradict).
    r_opp = entailment_guard(
        _RW_TXN_06_CLAIM,
        "Capital expenditures decreased in 2025 compared with 2024.",
    )
    assert r_opp.trusted is False
    assert r_opp.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # Negated premise directional cue must not validate an affirmative claim.
    r_neg_prem = entailment_guard(
        _RW_TXN_06_CLAIM,
        "Capital expenditures did not increase in 2025 compared with 2024.",
    )
    assert r_neg_prem.trusted is False

    # Negated directional claim is now represented with explicit polarity and periods
    # (never misclassified as an affirmative increase claim).
    dc_neg = _extract_directional_claim(
        "Capital expenditures did not increase in 2025 compared with 2024."
    )
    assert dc_neg is not None
    assert dc_neg.metric == "capital expenditures"
    assert dc_neg.direction == "increase"
    assert dc_neg.negated is True
    assert dc_neg.periods == (2025, 2024)


def test_e2d3b1_positive_controls_matching_direction_and_metric() -> None:
    # Exact increase match with percentage detail.
    assert (
        entailment_guard(
            "Capital expenditures increased in 2025 compared with 2024.",
            "Capital expenditures increased by 8% in 2025 compared with 2024.",
        ).trusted
        is True
    )
    # Matching decrease claim and decrease evidence.
    assert (
        entailment_guard(
            "Capital expenditures decreased in 2025 compared with 2024.",
            "Capital expenditures decreased in 2025 compared with 2024.",
        ).trusted
        is True
    )
    # Equivalent metric-linked directional clause wording (rose / went up / higher / YoY).
    assert (
        entailment_guard(
            "Texas Instruments' capital expenditures rose in 2025 compared with 2024.",
            "Capital expenditures significantly rose in 2025 compared with 2024.",
        ).trusted
        is True
    )
    assert (
        entailment_guard(
            "Capital expenditures grew year-over-year.",
            "There was an increase in capital expenditures year-over-year.",
        ).trusted
        is True
    )
    assert (
        entailment_guard(
            "Capital expenditures went down in 2025 compared with 2024.",
            "Capital expenditures were lower in 2025 compared with 2024.",
        ).trusted
        is True
    )


def test_e2d3b1_non_regression_qualitative_contradiction_and_neutral() -> None:
    from app.schemas.verification import NLILabel, NLIResult, NLIScores, Verdict
    from app.services.claim_reasoning import contradiction_guard
    from app.services.vector_store import RetrievedPassage
    from app.services.verdict_aggregation import experimental_m16_aggregation_policy
    from app.services.verification_pipeline import VerificationPipelineService

    # Non-directional qualitative claim stays eligible for entailment.
    assert (
        entailment_guard(
            "Capital expenditures remained elevated.",
            "We are nearing the end of our six-year elevated capital expenditures cycle.",
        ).trusted
        is True
    )
    assert (
        entailment_guard(
            "Our credit facility was undrawn.",
            "As of December 31, 2025, our credit facility was undrawn.",
        ).trusted
        is True
    )
    # Contradiction guard unaffected for directional claim.
    assert (
        contradiction_guard(
            _RW_TXN_06_CLAIM,
            "Capital expenditures decreased in 2025 compared with 2024.",
        ).trusted
        is True
    )

    # Raw NLI contradiction and neutral pass through unmodified.
    for label, scores, expected_verdict in (
        (NLILabel.CONTRADICTION, NLIScores(entailment=0.05, contradiction=0.90, neutral=0.05), Verdict.CONTRADICTED),
        (NLILabel.NEUTRAL, NLIScores(entailment=0.05, contradiction=0.05, neutral=0.90), Verdict.INSUFFICIENT_EVIDENCE),
    ):
        class _Ret:
            def retrieve(self, **_kw):
                return [
                    RetrievedPassage(
                        text=_RW_TXN_06_EV4,
                        source_type="pdf",
                        source_id="doc-txn-nr",
                        chunk_index=140,
                        score=0.90,
                        locator_type="pdf_page",
                        locator={"page_number": 28},
                    )
                ]

        class _NLI:
            model_id = "test-nli"
            model_revision = "rev-test"

            def evaluate(self, claim_text: str, evidence):
                return tuple(
                    NLIResult(
                        evidence_id=item.evidence_id,
                        model_id=self.model_id,
                        model_revision=self.model_revision,
                        predicted_label=label,
                        scores=scores,
                    )
                    for item in evidence
                )

        svc = VerificationPipelineService(retrieval_service=_Ret(), nli_provider=_NLI())
        rep = svc.verify_text(_RW_TXN_06_CLAIM, policy=experimental_m16_aggregation_policy())
        assert rep.overall_verdict is expected_verdict
        ev = rep.claims[0].atomic_claims[0].evidence_items[0]
        assert ev.nli_label is label
        assert ev.entailment_withheld_reason is None


# ---------------------------------------------------------------------------
# E2-D3-B.2: Period-aligned and polarity-aware directional entailment
# ---------------------------------------------------------------------------


def test_e2d3b2_period_alignment_exact_wrong_reversed_missing_unscoped() -> None:
    claim = "Capital expenditures increased in 2025 compared with 2024."

    # 1. Exact same ordered comparison periods allowed.
    assert (
        entailment_guard(
            claim,
            "Capital expenditures increased in 2025 compared with 2024.",
        ).trusted
        is True
    )
    assert (
        entailment_guard(
            claim,
            "Capital expenditures increased from 2024 to 2025.",
        ).trusted
        is True
    )

    # 2. Wrong reporting periods (2023 vs 2022) withheld, including when 2025/2024
    #    appear in an unrelated sentence.
    r_wrong = entailment_guard(
        claim,
        "Capital expenditures increased in 2023 compared with 2022.",
    )
    assert r_wrong.trusted is False

    r_wrong_other_sent = entailment_guard(
        claim,
        "Capital expenditures increased in 2023 compared with 2022. "
        "Revenue increased in 2025 compared with 2024.",
    )
    assert r_wrong_other_sent.trusted is False
    assert r_wrong_other_sent.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # 3. Reversed comparison period order (2024 vs 2025) withheld.
    r_rev = entailment_guard(
        claim,
        "Capital expenditures increased in 2024 compared with 2025.",
    )
    assert r_rev.trusted is False
    assert r_rev.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # 4. Missing comparison year (only 2025) withheld, including when 2024 is in another sentence.
    r_missing = entailment_guard(claim, "Capital expenditures increased in 2025.")
    assert r_missing.trusted is False

    r_missing_split = entailment_guard(
        claim,
        "Capital expenditures increased in 2025. Revenue increased in 2024.",
    )
    assert r_missing_split.trusted is False
    assert r_missing_split.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # 5. Unscoped directional evidence withheld for period-specific claim.
    r_unscoped = entailment_guard(claim, "Capital expenditures increased.")
    assert r_unscoped.trusted is False


def test_e2d3b2_negated_directional_claim_matrix() -> None:
    from app.services.claim_reasoning import _extract_directional_claim

    aff_claim = "Capital expenditures increased in 2025 compared with 2024."
    neg_claim = "Capital expenditures did not increase in 2025 compared with 2024."

    dc = _extract_directional_claim(neg_claim)
    assert dc is not None
    assert (dc.metric, dc.direction, dc.negated, dc.periods) == (
        "capital expenditures",
        "increase",
        True,
        (2025, 2024),
    )

    # Affirmative claim matrix.
    assert entailment_guard(aff_claim, "Capital expenditures increased in 2025 compared with 2024.").trusted is True
    assert entailment_guard(aff_claim, "Capital expenditures decreased in 2025 compared with 2024.").trusted is False
    assert entailment_guard(aff_claim, "Capital expenditures did not increase in 2025 compared with 2024.").trusted is False

    # Negated claim matrix.
    assert entailment_guard(neg_claim, "Capital expenditures increased in 2025 compared with 2024.").trusted is False
    assert entailment_guard(neg_claim, "Capital expenditures did not increase in 2025 compared with 2024.").trusted is True
    assert entailment_guard(neg_claim, "Capital expenditures decreased in 2025 compared with 2024.").trusted is True
    assert entailment_guard(neg_claim, "Capital expenditures remained unchanged in 2025 compared with 2024.").trusted is True
    r_elev = entailment_guard(
        neg_claim,
        "We are nearing the end of our six-year elevated capital expenditures cycle.",
    )
    assert r_elev.trusted is False

    # Negated claim still enforces period alignment and order.
    r_neg_rev = entailment_guard(
        neg_claim,
        "Capital expenditures decreased in 2024 compared with 2025.",
    )
    assert r_neg_rev.trusted is False
    assert r_neg_rev.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    r_neg_wrong_sent = entailment_guard(
        neg_claim,
        "Capital expenditures decreased in 2023 compared with 2022. "
        "Revenue decreased in 2025 compared with 2024.",
    )
    assert r_neg_wrong_sent.trusted is False
    assert r_neg_wrong_sent.reason_code == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"

    # Symmetric negated decrease claim.
    neg_dec = "Capital expenditures did not decrease in 2025 compared with 2024."
    assert entailment_guard(neg_dec, "Capital expenditures increased in 2025 compared with 2024.").trusted is True
    assert entailment_guard(neg_dec, "Capital expenditures remained unchanged in 2025 compared with 2024.").trusted is True
    assert entailment_guard(neg_dec, "Capital expenditures decreased in 2025 compared with 2024.").trusted is False
    assert entailment_guard(neg_dec, "Capital expenditures did not increase in 2025 compared with 2024.").trusted is False


def test_e2d3b2_negated_claim_unrelated_negation_and_raw_nli_preserved() -> None:
    from app.schemas.verification import NLILabel, NLIResult, NLIScores, Verdict
    from app.services.vector_store import RetrievedPassage
    from app.services.verdict_aggregation import ReasonCode, experimental_m16_aggregation_policy
    from app.services.verification_pipeline import VerificationPipelineService

    neg_claim = "Capital expenditures did not increase in 2025 compared with 2024."
    bad_ev = "Capital expenditures increased in 2025 compared with 2024."

    class _Ret:
        def retrieve(self, **_kw):
            return [
                RetrievedPassage(
                    text=bad_ev,
                    source_type="pdf",
                    source_id="doc-txn-b2",
                    chunk_index=140,
                    score=0.90,
                    locator_type="pdf_page",
                    locator={"page_number": 28},
                )
            ]

    class _NLI:
        model_id = "test-nli"
        model_revision = "rev-test"

        def evaluate(self, claim_text: str, evidence):
            return tuple(
                NLIResult(
                    evidence_id=item.evidence_id,
                    model_id=self.model_id,
                    model_revision=self.model_revision,
                    predicted_label=NLILabel.ENTAILMENT,
                    scores=NLIScores(entailment=0.88, contradiction=0.04, neutral=0.08),
                )
                for item in evidence
            )

    svc = VerificationPipelineService(retrieval_service=_Ret(), nli_provider=_NLI())
    rep = svc.verify_text(neg_claim, policy=experimental_m16_aggregation_policy())
    assert rep.overall_verdict is Verdict.INSUFFICIENT_EVIDENCE
    atomic = rep.claims[0].atomic_claims[0]
    assert atomic.reason_code is ReasonCode.ENTAILMENT_NOT_TRUSTED
    ev = atomic.evidence_items[0]
    assert ev.nli_label is NLILabel.ENTAILMENT
    assert abs(ev.nli_scores.entailment - 0.88) < 1e-9
    assert ev.decisive is False
    assert ev.entailment_withheld_reason == "DIRECTIONAL_CLAIM_WITHOUT_DIRECTIONAL_EVIDENCE"




