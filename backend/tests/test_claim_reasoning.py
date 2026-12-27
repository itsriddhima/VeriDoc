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
