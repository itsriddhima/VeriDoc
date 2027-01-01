"""Regression tests for evidence windowing and table-row boundary detection."""

from __future__ import annotations

import pytest

from app.schemas.verification import EvidenceItem
from app.services.evidence_windowing import (
    WINDOW_2_STRATEGY,
    build_window_2_windows,
)
from app.services.vector_store import RetrievedPassage


def _make_evidence(
    text: str,
    *,
    source_id: str = "northstar-doc",
    chunk_index: int = 4,
    page_number: int = 2,
    score: float = 0.91,
) -> EvidenceItem:
    return EvidenceItem.from_retrieved_passage(
        RetrievedPassage(
            text=text,
            source_type="pdf",
            source_id=source_id,
            chunk_index=chunk_index,
            score=score,
            locator_type="page",
            locator={"page_number": page_number},
        )
    )


# Verbatim Chunk 4 extracted from Northstar Meridian Dynamics PDF page 2 (chunk_size=800, overlap=120).
NORTHSTAR_LEAVE_CHUNK = (
    "3. Employee Leave Policy\n"
    "Northstar Meridian Dynamics provides paid leave to support rest, health, and family responsibilities.\n"
    "Leave accrues on a monthly basis starting from an employee\u2019s first day of employment, and requests\n"
    "for annual leave exceeding 3 consecutive working days must be submitted at least 14 calendar\n"
    "days in advance.\n"
    "Leave Category Annual Entitlement Carry-Over Limit Notes & Eligibility\n"
    "Annual Paid Leave\n"
    "(PTO)\n"
    "22 working days\n"
    "per year\n"
    "Up to 5 days Accrues at 1.83 days per month; unused days\n"
    "above 5 expire on December 31.\n"
    "Paid Sick Leave 10 working days\n"
    "per year\n"
    "No carry-\n"
    "over\n"
    "Medical certificate required after 3 consecutive\n"
    "days of absence.\n"
    "Parental Leave 16 weeks paid\n"
    "(100% salary)\n"
    "Not\n"
    "applicable\n"
    "Available after 12 months of continuous service;\n"
    "must be taken within 1"
)

# Verbatim Chunk 6 extracted from Northstar Meridian Dynamics PDF page 2.
NORTHSTAR_NOTICE_CHUNK = (
    "hardware by their final working\n"
    "day.\n"
    "Employment Tier / Status Required Notice Period Exit Process Requirement\n"
    "Probationary Employees (First 90\n"
    "days)\n"
    "14 calendar days (2\n"
    "weeks)\n"
    "Brief handover meeting with direct\n"
    "manager.\n"
    "Standard Full-Time Staff 30 calendar days (1\n"
    "month)\n"
    "Written handover plan and HR exit\n"
    "interview.\n"
    "Directors & Executive Leadership 60 calendar days (2\n"
    "months)\n"
    "Executive transition briefing and board\n"
    "notification.\n"
    "Final compensation, including any accrued but unused Annual Paid Leave, is disbursed within 10\n"
    "business days following the employee\u2019s last day of service. Paid Sick Leave is not paid out upon\n"
    "resignation or termination.\n"
    "Northstar Meridian Dynamics \u2014 Employee Policy Manual (NMD-HR-2026-01) Page 2 of 3"
)


def test_northstar_leave_table_rows_are_never_combined() -> None:
    ev = _make_evidence(NORTHSTAR_LEAVE_CHUNK, chunk_index=4, page_number=2)
    windows = build_window_2_windows(ev)

    # The "3." heading marker stays attached to its heading (it is not an
    # orphan one-token sentence), so the prose run is [0, 1] -> one window
    # (0, 1) followed by isolated rows (2,), (3,), (4,).
    assert [w.sentence_indices for w in windows] == [(0, 1), (2,), (3,), (4,)]
    assert [w.is_overlapping for w in windows] == [False, False, False, False]

    annual_win, sick_win, parental_win = windows[1], windows[2], windows[3]

    # Individual rows contain only their own row content.
    assert "Annual Paid Leave" in annual_win.text
    assert "22 working days" in annual_win.text
    assert "Paid Sick Leave" not in annual_win.text
    assert "10 working days" not in annual_win.text
    assert "Parental Leave" not in annual_win.text

    assert "Paid Sick Leave" in sick_win.text
    assert "10 working days" in sick_win.text
    assert "Annual Paid Leave" not in sick_win.text
    assert "22 working days" not in sick_win.text
    assert "Parental Leave" not in sick_win.text

    assert "Parental Leave" in parental_win.text
    assert "Paid Sick Leave" not in parental_win.text

    # No window mixes annual leave row and sick leave row, or prose and table row.
    for w in windows:
        assert not ("22 working days" in w.text and "10 working days" in w.text)
        assert not ("14 calendar" in w.text and "22 working days" in w.text)


def test_northstar_notice_table_rows_isolated_while_trailing_prose_windows() -> None:
    ev = _make_evidence(NORTHSTAR_NOTICE_CHUNK, chunk_index=6, page_number=2)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [
        (0,),
        (1,),
        (2,),
        (3,),
        (4, 5),
        (5, 6),
    ]
    assert [w.is_overlapping for w in windows] == [
        False,
        False,
        False,
        False,
        True,
        True,
    ]
    assert "Probationary Employees" in windows[1].text
    assert "Standard Full-Time Staff" not in windows[1].text
    assert "Standard Full-Time Staff" in windows[2].text
    assert "Directors & Executive Leadership" not in windows[2].text
    assert "Directors & Executive Leadership" in windows[3].text
    assert "Final compensation" not in windows[3].text


def test_table_window_preserves_full_provenance_and_metadata_contracts() -> None:
    ev = _make_evidence(
        NORTHSTAR_LEAVE_CHUNK,
        source_id="nmd-hr-2026-01",
        chunk_index=4,
        page_number=2,
        score=0.87,
    )
    windows = build_window_2_windows(ev)
    sick_win = windows[3]

    assert sick_win.parent_evidence_id == ev.evidence_id
    assert sick_win.source_type == "pdf"
    assert sick_win.source_id == "nmd-hr-2026-01"
    assert sick_win.chunk_index == 4
    assert sick_win.sentence_indices == (4,)
    assert sick_win.strategy == WINDOW_2_STRATEGY
    assert sick_win.is_overlapping is False
    assert sick_win.retrieval_score == 0.87
    assert sick_win.window_id.startswith("win1_")

    item = sick_win.to_evidence_item()
    assert item.source_type == "pdf"
    assert item.source_id == "nmd-hr-2026-01"
    assert item.chunk_index == 4
    assert item.retrieval_score == 0.87
    assert item.locator_type == "page"
    assert item.locator is not None
    assert item.locator["page_number"] == 2
    assert item.locator["window_id"] == sick_win.window_id
    assert item.locator["parent_evidence_id"] == ev.evidence_id
    assert item.locator["sentence_indices"] == [4]
    assert item.locator["strategy"] == WINDOW_2_STRATEGY
    assert item.locator["is_overlapping"] is False

    # Deterministic IDs across repeated calls.
    repeat = build_window_2_windows(ev)
    assert [w.window_id for w in windows] == [w.window_id for w in repeat]


@pytest.mark.parametrize(
    "text",
    [
        "Annual Leave | 22 days | Up to 5 days.\nPaid Sick Leave | 10 days | None.",
        "Annual Leave\t22 days\tUp to 5 days.\nPaid Sick Leave\t10 days\tNone.",
        "Annual Leave   22 days   Up to 5 days. Paid Sick Leave   10 days   None.",
        (
            "Annual Paid Leave\n(PTO)\n22 working days\nper year\nUp to 5 days. "
            "Paid Sick Leave\n10 working days\nper year\nNo carry-over."
        ),
    ],
)
def test_two_row_table_does_not_combine_under_window_size_shortcut(text: str) -> None:
    ev = _make_evidence(text)
    windows = build_window_2_windows(ev)

    # Single-row windows are always preserved (never collapsed into a single
    # (0, 1) window by the prose window_size shortcut); single-line tables also
    # emit the 2-row overlapping window (0, 1).
    single_row = [w for w in windows if not w.is_overlapping]
    assert [w.sentence_indices for w in single_row] == [(0,), (1,)]
    assert "Annual" in single_row[0].text
    assert "Sick" not in single_row[0].text
    assert "Sick" in single_row[1].text
    assert "Annual" not in single_row[1].text

    if "\n(PTO)\n" in text:
        assert len(windows) == 2
    else:
        assert [w.sentence_indices for w in windows] == [(0,), (1,), (0, 1)]


def test_ordinary_prose_windowing_is_unchanged() -> None:
    one = _make_evidence("Only one prose sentence here.")
    w1 = build_window_2_windows(one)
    assert len(w1) == 1
    assert w1[0].sentence_indices == (0,)
    assert w1[0].text == one.text
    assert w1[0].is_overlapping is False

    two = _make_evidence("First prose sentence. Second prose sentence.")
    w2 = build_window_2_windows(two)
    assert len(w2) == 1
    assert w2[0].sentence_indices == (0, 1)
    assert w2[0].text == two.text
    assert w2[0].is_overlapping is False

    four = _make_evidence(
        "Sentence one. Sentence two. Sentence three. Sentence four."
    )
    w4 = build_window_2_windows(four)
    assert [w.sentence_indices for w in w4] == [(0, 1), (1, 2), (2, 3)]
    assert [w.text for w in w4] == [
        "Sentence one. Sentence two.",
        "Sentence two. Sentence three.",
        "Sentence three. Sentence four.",
    ]
    assert all(w.is_overlapping for w in w4)


def test_line_wrapped_pdf_prose_preserves_window_2_behavior() -> None:
    wrapped_prose = (
        "Full-time employees are expected to work a standard 40-hour workweek, Monday through Friday.\n"
        "Normal daily working hours are 9:00 AM to 5:30 PM local office time, which includes a 30-\n"
        "minute unpaid lunch break taken between 12:00 PM and 2:00 PM. "
        "To support team collaboration across time zones, all staff must be available during core\n"
        "collaboration hours from 10:00 AM to 3:00 PM local time."
    )
    ev = _make_evidence(wrapped_prose, chunk_index=2, page_number=1)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0, 1), (1, 2)]
    assert all(w.is_overlapping for w in windows)


def test_table_aware_path_enforces_max_windows() -> None:
    text = "\n".join(f"Row {i} | Value {i} | Note {i}." for i in range(5))
    ev = _make_evidence(text)
    with pytest.raises(ValueError, match="exceeding max_windows=3"):
        build_window_2_windows(ev, max_windows=3)


# Verbatim PTO table region extracted from Kestrel Robotics Employee Handbook (2026) page 4 via pypdf.
KESTREL_PTO_CHUNK = (
    "Any accrued balance exceeding the carryover cap on December 31 is forfeited, except for employees residing in states\n"
    "where forfeiture is prohibited by law.\n"
    "Completed Tenure Annual PTO (Hours) Annual PTO (Days) Bi-Weekly Accrual\n"
    "(Hrs)\n"
    "Max Carryover (Hrs)\n"
    "0 to 2 years 120 15 days 4.62 80\n"
    "3 to 5 years 160 20 days 6.15 80\n"
    "6 to 9 years 184 23 days 7.08 80\n"
    "10+ years 200 25 days 7.69 80\n"
    "*Footnote 3: Part-Time Regular employees accrue PTO at 50% of the full-time bi-weekly rate shown above. "
    "Munich Field Office employees receive 30\n"
    "statutory vacation days per calendar year plus separate paid sick leave per German law "
    "(Entgeltfortzahlungsgesetz) and are excluded from the U.S.\n"
    "PTO accrual table."
)


def test_kestrel_pto_table_rows_isolated_with_header_and_footnote_preserved() -> None:
    ev = _make_evidence(
        KESTREL_PTO_CHUNK,
        source_id="kestrel-handbook-2026",
        chunk_index=5,
        page_number=4,
        score=0.89,
    )
    windows = build_window_2_windows(ev)

    all_row_windows = [
        w
        for w in windows
        if any(
            tier in w.text
            for tier in ("0 to 2 years", "3 to 5 years", "6 to 9 years", "10+ years")
        )
    ]
    # 4 single-row + 3 two-row + 2 three-row + 1 four-row sliding windows sharing the active header.
    assert len(all_row_windows) == 10

    row_windows = [w for w in all_row_windows if len(w.sentence_indices) == 1]
    assert len(row_windows) == 4

    expected_tiers = [
        ("0 to 2 years", "15 days", "4.62"),
        ("3 to 5 years", "20 days", "6.15"),
        ("6 to 9 years", "23 days", "7.08"),
        ("10+ years", "25 days", "7.69"),
    ]
    for win, (tier, days, accrual) in zip(row_windows, expected_tiers):
        # Row carries its column header context.
        assert "Completed Tenure Annual PTO (Hours) Annual PTO (Days) Bi-Weekly Accrual" in win.text
        assert "Max Carryover (Hrs)" in win.text
        # Row contains its own values.
        assert tier in win.text
        assert days in win.text
        assert accrual in win.text
        # Row is NOT merged with other rows or unrelated prose/footnote.
        for other_tier, _, _ in expected_tiers:
            if other_tier != tier:
                assert other_tier not in win.text
        assert "Footnote 3" not in win.text
        assert "forfeiture is prohibited" not in win.text
        assert win.is_overlapping is False
        assert win.parent_evidence_id == ev.evidence_id
        assert win.source_id == "kestrel-handbook-2026"
        assert win.chunk_index == 5

    # Footnote is preserved outside row windows.
    footnote_windows = [w for w in windows if "Footnote 3" in w.text]
    assert footnote_windows
    assert "Part-Time Regular employees accrue PTO at 50%" in footnote_windows[0].text
    assert "0 to 2 years" not in footnote_windows[0].text
    assert "10+ years" not in footnote_windows[0].text


def test_short_metadata_block_is_not_split_as_table() -> None:
    meta = (
        "Northstar Meridian Dynamics\n"
        "Document ID: NMD-HR-2026-01\n"
        "Effective: January 1, 2026\n"
        "Page 1 of 3"
    )
    ev = _make_evidence(meta, chunk_index=0, page_number=1)
    windows = build_window_2_windows(ev)
    assert len(windows) == 1
    assert windows[0].text == meta
    assert windows[0].sentence_indices == (0,)


def test_multi_row_financial_fcf_reconciliation_tables() -> None:
    # Mirrors 10-K Free Cash Flow reconciliation tables (e.g., FTNT, DDOG, TXN, CSCO).
    fcf_chunk = (
        "Non-GAAP Free Cash Flow is defined as operating cash flow less capital expenditures.\n"
        "Year Ended December 31, 2025 (in thousands)\n"
        "Net cash provided by operating activities $1,050,135 $827,491\n"
        "Less: Purchases of property and equipment (49,578) (34,123)\n"
        "Less: Capitalized software development costs (85,840) (61,456)\n"
        "Free cash flow $914,717 $731,912\n"
        "*Footnote 1: Free cash flow is a non-GAAP financial measure."
    )
    ev = _make_evidence(
        fcf_chunk,
        source_id="ddog-10k-2025",
        chunk_index=12,
        page_number=59,
        score=0.93,
    )
    windows = build_window_2_windows(ev)

    # Single-row windows are preserved (is_overlapping=False).
    header_prefix = "Year Ended December 31, 2025 (in thousands)\n"
    single_row = [w for w in windows if len(w.sentence_indices) == 1 and w.text.startswith(header_prefix)]
    assert len(single_row) == 4
    assert all(not w.is_overlapping for w in single_row)

    # 2-row, 3-row, and 4-row sliding windows are generated with active header and provenance.
    two_row = [w for w in windows if len(w.sentence_indices) == 2 and w.text.startswith(header_prefix)]
    three_row = [w for w in windows if len(w.sentence_indices) == 3 and w.text.startswith(header_prefix)]
    four_row = [w for w in windows if len(w.sentence_indices) == 4 and w.text.startswith(header_prefix)]
    assert len(two_row) == 3
    assert len(three_row) == 2
    assert len(four_row) == 1
    assert all(w.is_overlapping for w in two_row + three_row + four_row)

    # All 4 reconciliation values appear together in the 4-row window and across consecutive 3-row windows;
    # multi-row windows never include prose or footnote.
    assert (
        "1,050,135" in four_row[0].text
        and "49,578" in four_row[0].text
        and "85,840" in four_row[0].text
        and "914,717" in four_row[0].text
    )
    assert any(
        "1,050,135" in w.text and "49,578" in w.text and "85,840" in w.text
        for w in three_row
    )
    assert any(
        "49,578" in w.text and "85,840" in w.text and "914,717" in w.text
        for w in three_row
    )
    for w in single_row + two_row + three_row + four_row:
        assert w.text.startswith("Year Ended December 31, 2025 (in thousands)\n")
        assert "Footnote 1" not in w.text
        assert "Non-GAAP Free Cash Flow is defined" not in w.text
        assert w.source_id == "ddog-10k-2025"
        assert w.chunk_index == 12
        assert w.locator == {"page_number": 59}
        assert w.parent_evidence_id == ev.evidence_id


def test_unrelated_adjacent_tables_never_cross_boundaries() -> None:
    adjacent_tables = (
        "Revenue by Region (in millions)\n"
        "Americas   1,200   1,000\n"
        "EMEA   800   700\n"
        "Free Cash Flow Reconciliation (in millions)\n"
        "Cash flow from operations   7,153   6,318\n"
        "Capital expenditures   (4,550)   (4,820)\n"
        "Proceeds from CHIPS Act incentives   335   150\n"
        "Free cash flow (non-GAAP)   2,938   1,648"
    )
    ev = _make_evidence(
        adjacent_tables,
        source_id="txn-10k-2025",
        chunk_index=7,
        page_number=29,
    )
    windows = build_window_2_windows(ev)

    t1_terms = ("Americas", "EMEA")
    t2_terms = ("Cash flow from operations", "Capital expenditures", "Proceeds from CHIPS Act", "Free cash flow (non-GAAP)")

    for w in windows:
        has_t1 = any(t in w.text for t in t1_terms)
        has_t2 = any(t in w.text for t in t2_terms)
        assert not (has_t1 and has_t2), f"Window crossed table boundary: {w.text!r}"
        if has_t1:
            assert w.text.startswith("Revenue by Region (in millions)\n")
            assert "Free Cash Flow Reconciliation" not in w.text
        if has_t2:
            assert w.text.startswith("Free Cash Flow Reconciliation (in millions)\n")
            assert "Revenue by Region" not in w.text

    # Table 1 (2 rows) -> 2 single + 1 two-row = 3 windows; Table 2 (4 rows) -> 4 single + 3 two-row + 2 three-row + 1 four-row = 10 windows.
    assert len(windows) == 13


def test_table_windowing_output_is_deterministic_and_deduplicated() -> None:
    text = (
        "Free Cash Flow Summary (in millions)\n"
        "Operating cash flow   2,590.6   2,200.0\n"
        "Purchases of property and equipment   (364.8)   (310.0)\n"
        "Free cash flow   2,225.8   1,890.0"
    )
    ev = _make_evidence(text, source_id="ftnt-10k-2025", chunk_index=3, page_number=68)

    first = build_window_2_windows(ev)
    second = build_window_2_windows(ev)

    assert first == second
    assert [w.window_id for w in first] == [w.window_id for w in second]
    assert len({w.window_id for w in first}) == len(first)
    assert len({(w.sentence_indices, w.text) for w in first}) == len(first)


def test_headerless_table_generates_2_to_4_row_windows() -> None:
    headerless_fcf = (
        "Net cash provided by operating activities $1,050,135 $827,491\n"
        "Less: Purchases of property and equipment (49,578) (34,123)\n"
        "Less: Capitalized software development costs (85,840) (61,456)\n"
        "Free cash flow $914,717 $731,912"
    )
    ev = _make_evidence(
        headerless_fcf,
        source_id="ddog-10k-headerless",
        chunk_index=13,
        page_number=60,
        score=0.92,
    )
    windows = build_window_2_windows(ev)

    single_row = [w for w in windows if len(w.sentence_indices) == 1]
    two_row = [w for w in windows if len(w.sentence_indices) == 2]
    three_row = [w for w in windows if len(w.sentence_indices) == 3]
    four_row = [w for w in windows if len(w.sentence_indices) == 4]

    assert len(single_row) == 4
    assert all(not w.is_overlapping for w in single_row)
    assert len(two_row) == 3
    assert len(three_row) == 2
    assert len(four_row) == 1
    assert all(w.is_overlapping for w in two_row + three_row + four_row)
    assert (
        "1,050,135" in four_row[0].text
        and "49,578" in four_row[0].text
        and "85,840" in four_row[0].text
        and "914,717" in four_row[0].text
    )
    assert all(w.parent_evidence_id == ev.evidence_id for w in windows)
    assert all(w.locator == {"page_number": 60} for w in windows)
    assert windows == build_window_2_windows(ev)


def test_unrelated_adjacent_tables_without_keywords_or_with_blank_lines_never_merge() -> None:
    adjacent_no_keywords = (
        "Segment Revenue\n"
        "North America   1,200   1,000\n"
        "Europe   800   700\n"
        "Capital Expenditures by Type\n"
        "Data Center Equipment   450   380\n"
        "Network Infrastructure   210   190"
    )
    ev1 = _make_evidence(adjacent_no_keywords, source_id="seg-capex", chunk_index=1, page_number=10)
    w1 = build_window_2_windows(ev1)

    t1_terms = ("North America", "Europe")
    t2_terms = ("Data Center Equipment", "Network Infrastructure")
    for w in w1:
        has_t1 = any(t in w.text for t in t1_terms)
        has_t2 = any(t in w.text for t in t2_terms)
        assert not (has_t1 and has_t2), f"Window crossed table boundary: {w.text!r}"
        if has_t1:
            assert w.text.startswith("Segment Revenue\n")
        if has_t2:
            assert w.text.startswith("Capital Expenditures by Type\n")
    assert len(w1) == 6

    adjacent_blank_separated = (
        "North America   1,200   1,000\n"
        "Europe   800   700\n\n"
        "Data Center Equipment   450   380\n"
        "Network Infrastructure   210   190"
    )
    ev2 = _make_evidence(adjacent_blank_separated, source_id="blank-sep", chunk_index=2, page_number=11)
    w2 = build_window_2_windows(ev2)
    for w in w2:
        has_t1 = any(t in w.text for t in t1_terms)
        has_t2 = any(t in w.text for t in t2_terms)
        assert not (has_t1 and has_t2), f"Window crossed blank-line boundary: {w.text!r}"
    assert len(w2) == 6


def test_wrapped_cell_descriptions_are_not_mistaken_for_boundaries() -> None:
    wrapped_fcf = (
        "Year Ended December 31, 2025 (in thousands)\n"
        "Net cash provided by operating\n"
        "activities   $1,050,135   $827,491\n"
        "(including fiscal year 2025 summary adjustments)\n"
        "Less: Purchases of property and\n"
        "equipment per Schedule 2   (49,578)   (34,123)\n"
        "Less: Capitalized software development costs   (85,840)   (61,456)\n"
        "Free cash flow   $914,717   $731,912"
    )
    ev = _make_evidence(wrapped_fcf, source_id="wrapped-fcf", chunk_index=8, page_number=45)
    windows = build_window_2_windows(ev)

    header_prefix = "Year Ended December 31, 2025 (in thousands)\n"
    single_row = [w for w in windows if len(w.sentence_indices) == 1]
    two_row = [w for w in windows if len(w.sentence_indices) == 2]
    three_row = [w for w in windows if len(w.sentence_indices) == 3]
    four_row = [w for w in windows if len(w.sentence_indices) == 4]

    assert len(single_row) == 4
    assert len(two_row) == 3
    assert len(three_row) == 2
    assert len(four_row) == 1
    assert all(w.text.startswith(header_prefix) for w in windows)
    assert "Net cash provided by operating\nactivities   $1,050,135   $827,491" in single_row[0].text
    assert "(including fiscal year 2025 summary adjustments)" in single_row[0].text
    assert "Less: Purchases of property and\nequipment per Schedule 2   (49,578)   (34,123)" in single_row[1].text
    assert (
        "1,050,135" in four_row[0].text
        and "49,578" in four_row[0].text
        and "85,840" in four_row[0].text
        and "914,717" in four_row[0].text
    )


def test_wrapped_prose_with_embedded_numeric_line_not_classified_as_table() -> None:
    prose = (
        "The company maintained strong liquidity throughout the period.\n"
        "In fiscal year 2025, cash flow from operations reached\n"
        "$1,050 million, compared to $827 million in 2024\n"
        "and $700 million in 2023.\n"
        "Management expects capital expenditures to moderate next year."
    )
    ev = _make_evidence(prose, source_id="wrapped-prose-fcf", chunk_index=9, page_number=46)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0, 1), (1, 2)]
    assert all(w.is_overlapping for w in windows)
    assert "In fiscal year 2025, cash flow from operations reached" in windows[0].text
    assert "$1,050 million, compared to $827 million in 2024" in windows[0].text
    assert "$1,050 million, compared to $827 million in 2024" in windows[1].text
    assert "Management expects capital expenditures to moderate next year." in windows[1].text


def test_trailing_wrapped_suffix_attaches_to_final_table_row() -> None:
    text = (
        "Year Ended December 31, 2025 (in thousands)\n"
        "Operating cash flow   $1,050,135   $827,491\n"
        "Free cash flow   $914,717   $731,912\n"
        "(excluding Russia and Belarus)\n"
        "*Footnote 1: Non-GAAP measure."
    )
    ev = _make_evidence(text, source_id="trailing-suffix", chunk_index=10, page_number=47)
    windows = build_window_2_windows(ev)

    single_row = [w for w in windows if len(w.sentence_indices) == 1 and w.text.startswith("Year Ended")]
    two_row = [w for w in windows if len(w.sentence_indices) == 2 and w.text.startswith("Year Ended")]
    footnote = [w for w in windows if "Footnote 1" in w.text]

    assert len(single_row) == 2
    assert len(two_row) == 1
    assert "(excluding Russia and Belarus)" in single_row[1].text
    assert "(excluding Russia and Belarus)" in two_row[0].text
    assert len(footnote) == 1
    assert "(excluding Russia and Belarus)" not in footnote[0].text
    assert len(windows) == 4


@pytest.mark.parametrize("num_rows", [18, 25])
def test_long_tables_remain_bounded_within_max_windows_with_1_to_4_row_coverage(num_rows: int) -> None:
    header = "Segment Revenue (in millions)"
    rows = [f"Region {i:02d}   {100 + i}   {90 + i}" for i in range(num_rows)]
    ev = _make_evidence(
        "\n".join([header, *rows]),
        source_id=f"long-table-{num_rows}",
        chunk_index=11,
        page_number=48,
    )
    windows = build_window_2_windows(ev)

    assert len(windows) <= 64
    assert windows == build_window_2_windows(ev)
    assert len({w.window_id for w in windows}) == len(windows)
    assert all(w.text.startswith(f"{header}\n") for w in windows)
    assert all(w.parent_evidence_id == ev.evidence_id for w in windows)

    by_size = {
        size: [w for w in windows if len(w.sentence_indices) == size]
        for size in (1, 2, 3, 4)
    }
    assert len(by_size[1]) == num_rows
    assert all(not w.is_overlapping for w in by_size[1])
    for size in (2, 3, 4):
        assert len(by_size[size]) > 0
        assert all(w.is_overlapping for w in by_size[size])
        # First and last sliding positions are preserved for full-table span
        # (sentence index 0 is the table header).
        assert by_size[size][0].sentence_indices == tuple(range(1, 1 + size))
        assert by_size[size][-1].sentence_indices == tuple(
            range(1 + num_rows - size, 1 + num_rows)
        )


def test_multiline_prose_with_multiple_numeric_lines_not_classified_as_table() -> None:
    prose = (
        "The company reported strong financial results across all segments.\n"
        "In fiscal year 2025, revenue grew 12% to $1,050 million\n"
        "compared to 8% and $827 million in 2024, while operating margin\n"
        "rose from 18% to 22% in 2025 and free cash flow reached $500 million.\n"
        "Management expects capital expenditures to moderate next year."
    )
    ev = _make_evidence(prose, source_id="multiline-numeric-prose", chunk_index=12, page_number=49)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0, 1), (1, 2)]
    assert all(w.is_overlapping for w in windows)
    assert "In fiscal year 2025, revenue grew 12% to $1,050 million" in windows[0].text
    assert "rose from 18% to 22% in 2025 and free cash flow reached $500 million." in windows[0].text
    assert "rose from 18% to 22% in 2025 and free cash flow reached $500 million." in windows[1].text
    assert "Management expects capital expenditures to moderate next year." in windows[1].text


# ---------------------------------------------------------------------------
# E2-A: Pipe-delimited SEC 10-K table row fragmentation regressions
# ---------------------------------------------------------------------------


def test_e2a_rw_ddog_02_pipe_fcf_reconciliation_recovers_complete_operands() -> None:
    text = (
        "Year Ended December: 2025 | Col5: 2024 | Col7: 2023\n"
        "Col5: (in thousands)\n"
        "Col1: Net cash provided by operating activities | Col2: $ | Year Ended December: 1,050,135 | Col4: $ | Col5: 870,603 | 31,: $ | Col7: 659,954\n"
        "Col1: Less: Purchases of property and equipment | Year Ended December: (49,578) | Col5: (34,719) | Col7: (27,586)\n"
        "Col1: Less: Capitalized software development costs | Year Ended December: (85,840) | Col5: (60,781) | Col7: (34,820)\n"
        "Col1: Free cash flow | Col2: $ | Year Ended December: 914,717 | Col4: $ | Col5: 775,103 | 31,: $ | Col7: 597,548\n\n"
        "Critical Accounting Estimates\n\n"
        "Our financial statements are prepared in accordance with GAAP."
    )
    ev = _make_evidence(text, source_id="DOC-DDOG-2025", chunk_index=401, page_number=59)
    windows = build_window_2_windows(ev)

    required = ("1,050,135", "49,578", "85,840", "914,717")
    complete = [w for w in windows if all(tok in w.text for tok in required)]
    assert len(complete) == 1
    assert complete[0].sentence_indices == (2, 3, 4, 5)
    assert complete[0].is_overlapping is True
    # Original evidence text (including standalone "$ |" cells) is preserved verbatim.
    assert "Col2: $ | Year Ended December: 1,050,135" in complete[0].text
    assert "Col2: $ | Year Ended December: 914,717" in complete[0].text
    assert "Critical Accounting Estimates" not in complete[0].text


def test_e2a_rw_txn_01_pipe_fcf_reconciliation_recovers_complete_operands() -> None:
    text = (
        "31,: $ 7,153 | Col3: $ | Col4: 6,318\n"
        "Col1: Capital expenditures | For Years Ended December 31,: (4,550) | Col4: (4,820)\n"
        "Col1: Proceeds from CHIPS Act incentives | For Years Ended December 31,: 335 | Col4: —\n"
        "Col1: Free cash flow (non-GAAP) | For Years Ended December 31,: $ 2,938 | Col3: $ | Col4: 1,498\n"
        "Col1: Revenue | For Years Ended December 31,: $ 17,682 | Col3: $ | Col4: 15,641\n"
        "Col1: Cash flow from operations as a percentage of revenue (GAAP) | For Years Ended December 31,: 40.5 % | Col4: 40.4 %\n"
        "Col1: Free cash flow as a percentage of revenue (non-GAAP) | For Years Ended December 31,: 16.6 % | Col4: 9.6 %\n\n"
        "* Includes cash benefits of $335 million and $588 million from the CHIPS Act ITC."
    )
    ev = _make_evidence(text, source_id="DOC-TXN-2025", chunk_index=146, page_number=29)
    windows = build_window_2_windows(ev)

    required = ("7,153", "4,550", "335", "2,938")
    complete = [w for w in windows if all(tok in w.text for tok in required)]
    assert len(complete) >= 1
    four_row = [w for w in complete if w.sentence_indices == (0, 1, 2, 3)]
    assert len(four_row) == 1
    # Original text preserved verbatim (including "$ |" cells).
    assert "31,: $ 7,153 | Col3: $ | Col4: 6,318" in four_row[0].text
    assert "For Years Ended December 31,: $ 2,938 | Col3: $ | Col4: 1,498" in four_row[0].text
    assert "CHIPS Act ITC" not in four_row[0].text


def test_e2a_rw_csco_01_captioned_pipe_fcf_recovers_complete_operands() -> None:
    text = (
        "Cash Flow from Operating Activities to Free Cash Flow (In millions, except percentages)\n\n"
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: Cash Flow from Operating Activities | Col3: $ | July 25, 2026: 14,177\n"
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: Capital Expenditures* | July 25, 2026: (1,410)\n"
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: Free Cash Flow-Non-GAAP | Col3: $ | July 25, 2026: 12,767\n"
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: Capital Returned to Shareholders | Col3: $ | July 25, 2026: 12,659\n"
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: Free Cash Flow Returned to Shareholders | July 25, 2026:"
    )
    ev = _make_evidence(text, source_id="DOC-CSCO-2026", chunk_index=71, page_number=17)
    windows = build_window_2_windows(ev)

    required = ("14,177", "1,410", "12,767")
    complete = [w for w in windows if all(tok in w.text for tok in required)]
    assert len(complete) >= 1
    assert any(w.sentence_indices == (1, 2, 3) for w in complete)
    # Original text preserved verbatim.
    target = next(w for w in complete if w.sentence_indices == (1, 2, 3))
    assert "Col3: $ | July 25, 2026: 14,177" in target.text
    assert "Capital Expenditures* | July 25, 2026: (1,410)" in target.text
    assert "Col3: $ | July 25, 2026: 12,767" in target.text


def test_e2a_rw_csco_04_rpo_pipe_table_recovers_complete_operands() -> None:
    text = (
        "Total.............................................................................................................................. | Col2: $ | July 25, 2026: 46,734 $ | 26, 2025: 43,533\n"
        "[Table: Remaining Performance Obligations (RPO)] Col1: Deferred revenue................................................................................................................ | Col2: $ | July 25, 2026: 29,781 $ | 26, 2025: 28,779\n"
        "[Table: Remaining Performance Obligations (RPO)] Col1: Unbilled contract revenue.................................................................................................. | July 25, 2026: 16,953 | 26, 2025: 14,754\n"
        "[Table: Remaining Performance Obligations (RPO)] Col1:"
    )
    ev = _make_evidence(text, source_id="DOC-CSCO-2026", chunk_index=676, page_number=93)
    windows = build_window_2_windows(ev)

    # E2-A.1 fail-closed policy: row 0 lacks its caption and leading key because
    # the chunker truncated "[Table: ...] Col1:". Within an isolated chunk, it
    # cannot be distinguished from the final row of an unrelated table sharing
    # the same date column keys, so it must NOT merge with captioned rows 1-2.
    assert all(not ("46,734" in w.text and ("29,781" in w.text or "16,953" in w.text)) for w in windows)
    assert any(w.sentence_indices == (0,) and "46,734" in w.text for w in windows)

    # The two complete captioned RPO rows still merge cleanly under Case 1.
    captioned_pair = [w for w in windows if w.sentence_indices == (1, 2)]
    assert len(captioned_pair) == 1
    assert "Col2: $ | July 25, 2026: 29,781" in captioned_pair[0].text
    assert "July 25, 2026: 16,953" in captioned_pair[0].text


def test_e2a_distinct_captioned_tables_with_matching_pipe_counts_never_merge() -> None:
    text = (
        "[Table: Segment Revenue] Col1: Americas | Col2: $ | FY2025: 1,200 | FY2024: 1,000\n"
        "[Table: Segment Revenue] Col1: EMEA | Col2: $ | FY2025: 800 | FY2024: 700\n"
        "[Table: Capital Expenditures] Col1: Data Center | Col2: $ | FY2025: 450 | FY2024: 380\n"
        "[Table: Capital Expenditures] Col1: Networking | Col2: $ | FY2025: 210 | FY2024: 190"
    )
    ev = _make_evidence(text, source_id="distinct-captioned", chunk_index=1, page_number=10)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_t1 = "Americas" in w.text or "EMEA" in w.text
        has_t2 = "Data Center" in w.text or "Networking" in w.text
        assert not (has_t1 and has_t2), f"Window crossed distinct table captions: {w.text!r}"
    assert len(windows) == 6


def test_e2a_different_column_keys_with_same_column_count_never_merge() -> None:
    text = (
        "Col1: Revenue | Year Ended December 31, 2025: $ 1,000 | Col4: 900\n"
        "Col1: Cash | As of June 30, 2025: $ 500 | Col4: 450"
    )
    ev = _make_evidence(text, source_id="diff-col-keys", chunk_index=2, page_number=11)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


def test_e2a_blank_line_still_blocks_pipe_table_merge() -> None:
    text = (
        "[Table: Cash Flows] Col1: Operating cash flow | Col2: $ | FY2025: 1,050 | FY2024: 870\n\n"
        "[Table: Cash Flows] Col1: Free cash flow | Col2: $ | FY2025: 914 | FY2024: 775"
    )
    ev = _make_evidence(text, source_id="blank-pipe", chunk_index=3, page_number=12)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


def test_e2a_captioned_row_followed_by_uncaptioned_row_fails_closed() -> None:
    text = (
        "[Table: Cash Flows] Col1: Operating cash flow | Col2: $ | FY2025: 1,050 | FY2024: 870\n"
        "Col1: Free cash flow | Col2: $ | FY2025: 914 | FY2024: 775"
    )
    ev = _make_evidence(text, source_id="cap-to-uncap", chunk_index=4, page_number=13)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


# ---------------------------------------------------------------------------
# E2-A Independent Audit: Adversarial structural generalisation tests
# ---------------------------------------------------------------------------


def test_audit_case3_does_not_merge_mid_chunk_uncaptioned_row_into_captioned_table() -> None:
    # Reproduces defect: Case 3 previously fired mid-chunk without checking chunk start.
    text = (
        "Summary of Operations\n"
        "Total | FY2025: 1,200 | FY2024: 1,000\n"
        "[Table: Capital Expenditures] Col1: Data Center | FY2025: 450 | FY2024: 380\n"
        "[Table: Capital Expenditures] Col1: Networking | FY2025: 210 | FY2024: 190"
    )
    ev = _make_evidence(text, source_id="audit-case3-midchunk", chunk_index=5, page_number=14)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_total = "Total |" in w.text
        has_capex = "Data Center" in w.text or "Networking" in w.text
        assert not (has_total and has_capex), f"Mid-chunk uncaptioned row merged into captioned table: {w.text!r}"


def test_audit_case4_does_not_merge_mid_chunk_suffix_key_match() -> None:
    # Reproduces defect: Case 4 previously fired mid-chunk without checking chunk start.
    text = (
        "Section Header\n"
        "31,: $ 7,153 | Col3: $ | Col4: 6,318\n"
        "Col1: Capital expenditures | For Years Ended December 31,: (4,550) | Col4: (4,820)"
    )
    ev = _make_evidence(text, source_id="audit-case4-midchunk", chunk_index=6, page_number=15)
    windows = build_window_2_windows(ev)

    assert all(not ("7,153" in w.text and "4,550" in w.text) for w in windows)


def test_audit_case4_rejects_non_word_boundary_suffix_key_at_chunk_start() -> None:
    # Reproduces defect: bare endswith() allowed arbitrary partial suffix like "025" in "fy2025".
    text = (
        "025: $ 1,000 | Col3: $ | Col4: 900\n"
        "Col1: Revenue | FY2025: $ 2,000 | Col3: $ | Col4: 1,800"
    )
    ev = _make_evidence(text, source_id="audit-case4-partial-suffix", chunk_index=7, page_number=16)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


def test_audit_conflicting_standalone_currencies_do_not_merge() -> None:
    # Reproduces defect: standalone currency normalization discarded currency identity ($ vs EUR).
    text = (
        "[Table: Regional Revenue] Col1: US Sales | Col2: $ | FY2025: 1,000 | FY2024: 900\n"
        "[Table: Regional Revenue] Col1: EU Sales | Col2: € | FY2025: 800 | FY2024: 700"
    )
    ev = _make_evidence(text, source_id="audit-currency-conflict", chunk_index=8, page_number=17)
    windows = build_window_2_windows(ev)

    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


@pytest.mark.parametrize("currency", ["$", "US$", "USD", "€", "EUR", "£", "GBP", "¥"])
def test_audit_same_standalone_currency_normalizes_without_modifying_text(currency: str) -> None:
    text = (
        f"[Table: Summary] Col1: Operating | Col2: {currency} | FY2025: 1,050 | FY2024: 870\n"
        "[Table: Summary] Col1: Capital | FY2025: (136) | FY2024: (95)"
    )
    ev = _make_evidence(text, source_id=f"audit-curr-{currency}", chunk_index=9, page_number=18)
    windows = build_window_2_windows(ev)

    merged = [w for w in windows if w.sentence_indices == (0, 1)]
    assert len(merged) == 1
    assert f"Col2: {currency} |" in merged[0].text
    assert merged[0].text == text


def test_audit_empty_and_numeric_only_cells_and_column_count_mismatch() -> None:
    # Different column counts never merge for structured rows.
    text = (
        "[Table: Cash Flows] Col1: Operating | FY2025: 1,050 | FY2024: 870\n"
        "[Table: Cash Flows] Col1: Free | FY2025: 914"
    )
    ev = _make_evidence(text, source_id="audit-col-mismatch", chunk_index=10, page_number=19)
    windows = build_window_2_windows(ev)
    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)

    # Numeric-only unkeyed rows preserve legacy pipe-count behavior.
    unkeyed = "100 | 200 | 300\n400 | 500 | 600"
    ev_unkeyed = _make_evidence(unkeyed, source_id="audit-numeric-only", chunk_index=11, page_number=20)
    w_unkeyed = build_window_2_windows(ev_unkeyed)
    assert [w.sentence_indices for w in w_unkeyed] == [(0,), (1,), (0, 1)]
    assert w_unkeyed[2].text == unkeyed


def test_audit_repeated_or_inconsistent_captions_boundary_behavior() -> None:
    inconsistent = (
        "[Table: Cash Flows] Col1: Operating | Col2: $ | FY2025: 1,050 | FY2024: 870\n"
        "[Table: Cash Flow] Col1: Free | Col2: $ | FY2025: 914 | FY2024: 775"
    )
    ev = _make_evidence(inconsistent, source_id="audit-inconsistent-cap", chunk_index=12, page_number=21)
    windows = build_window_2_windows(ev)
    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)


def test_audit_single_currency_family_usd_aliases_stay_compatible() -> None:
    text = (
        "[Table: Summary] Col1: Operating | Col2: $ | FY2025: 1,050 | FY2024: 870\n"
        "[Table: Summary] Col1: Investing | Col2: USD | FY2025: (200) | FY2024: (150)\n"
        "[Table: Summary] Col1: Financing | Col2: US$ | FY2025: (100) | FY2024: (80)"
    )
    ev = _make_evidence(text, source_id="audit-usd-aliases", chunk_index=13, page_number=22)
    windows = build_window_2_windows(ev)
    assert any(w.sentence_indices == (0, 1, 2) for w in windows)
    three_row = next(w for w in windows if w.sentence_indices == (0, 1, 2))
    assert "Col2: $ |" in three_row.text
    assert "Col2: USD |" in three_row.text
    assert "Col2: US$ |" in three_row.text


def test_audit_pipe_window_preserves_provenance_and_source_order() -> None:
    text = (
        "[Table: FCF] Col1: Operating cash flow | Col2: $ | FY2025: 1,050 | FY2024: 870\n"
        "[Table: FCF] Col1: CapEx | FY2025: (136) | FY2024: (95)\n"
        "[Table: FCF] Col1: Free cash flow | Col2: $ | FY2025: 914 | FY2024: 775"
    )
    ev = _make_evidence(text, source_id="audit-prov", chunk_index=42, page_number=99, score=0.88)
    windows = build_window_2_windows(ev)
    assert len(windows) == 6
    raw_lines = text.splitlines()
    for w in windows:
        assert w.parent_evidence_id == ev.evidence_id
        assert w.source_id == "audit-prov"
        assert w.chunk_index == 42
        assert w.locator == {"page_number": 99}
        assert w.retrieval_score == 0.88
        expected_text = "\n".join(raw_lines[i] for i in w.sentence_indices)
        assert w.text == expected_text


# ---------------------------------------------------------------------------
# E2-A.1: Case 3 chunk-start ambiguity & identical-schema adjacent tables
# ---------------------------------------------------------------------------


def test_e2a1_case3_unrelated_row_at_chunk_start_never_merges_into_captioned_table() -> None:
    # Uncaptioned final row of an unrelated table at chunk index 0 (no leading Col1: key),
    # immediately followed by a captioned table sharing >= 2 specific period keys.
    text = (
        "Total | FY2025: 1,200 | FY2024: 1,000\n"
        "[Table: Capital Expenditures] Col1: Data Center | FY2025: 450 | FY2024: 380\n"
        "[Table: Capital Expenditures] Col1: Networking | FY2025: 210 | FY2024: 190"
    )
    ev = _make_evidence(text, source_id="e2a1-case3-unrelated", chunk_index=10, page_number=25)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_total = "Total |" in w.text
        has_capex = "Data Center" in w.text or "Networking" in w.text
        assert not (has_total and has_capex), f"Chunk-start uncaptioned row merged into captioned table: {w.text!r}"
    assert any(w.sentence_indices == (0,) for w in windows)
    assert any(w.sentence_indices == (1, 2) for w in windows)


def test_e2a1_case3_legitimate_truncated_continuation_at_chunk_start_fails_closed() -> None:
    # Structurally indistinguishable from an unrelated table row at chunk index 0:
    # the extractor-emitted "[Table: Segment Revenue] Col1: " prefix was cut off,
    # leaving no in-chunk proof that row 0 belongs to the following captioned table.
    text = (
        "Total | FY2025: 2,000 | FY2024: 1,700\n"
        "[Table: Segment Revenue] Col1: Americas | FY2025: 1,200 | FY2024: 1,000\n"
        "[Table: Segment Revenue] Col1: EMEA | FY2025: 800 | FY2024: 700"
    )
    ev = _make_evidence(text, source_id="e2a1-case3-truncated", chunk_index=11, page_number=26)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_total = "Total |" in w.text
        has_seg = "Americas" in w.text or "EMEA" in w.text
        assert not (has_total and has_seg), f"Ambiguous chunk-start row merged without caption proof: {w.text!r}"
    assert [w.sentence_indices for w in windows] == [(0,), (1,), (2,), (1, 2)]


@pytest.mark.parametrize(
    "caption",
    ["[Table: Financial Summary] ", ""],
    ids=["identical_repeated_caption", "missing_caption"],
)
def test_e2a1_identical_schema_adjacent_tables_with_blank_line_do_not_merge(caption: str) -> None:
    text = (
        f"{caption}Col1: Revenue | FY2025: 1,200 | FY2024: 1,000\n"
        f"{caption}Col1: Operating Income | FY2025: 400 | FY2024: 320\n\n"
        f"{caption}Col1: Cash | FY2025: 900 | FY2024: 800\n"
        f"{caption}Col1: Debt | FY2025: 500 | FY2024: 550"
    )
    ev = _make_evidence(text, source_id="e2a1-ident-blank", chunk_index=12, page_number=27)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_t1 = "Revenue" in w.text or "Operating Income" in w.text
        has_t2 = "Cash" in w.text or "Debt" in w.text
        assert not (has_t1 and has_t2), f"Blank-separated identical-schema tables merged: {w.text!r}"
    assert [w.sentence_indices for w in windows] == [(0,), (1,), (0, 1), (2,), (3,), (2, 3)]


def test_e2a1_identical_schema_adjacent_tables_with_heading_boundary_do_not_merge() -> None:
    text = (
        "[Table: Financial Summary] Col1: Revenue | FY2025: 1,200 | FY2024: 1,000\n"
        "[Table: Financial Summary] Col1: Operating Income | FY2025: 400 | FY2024: 320\n"
        "Balance Sheet Highlights\n"
        "[Table: Financial Summary] Col1: Cash | FY2025: 900 | FY2024: 800\n"
        "[Table: Financial Summary] Col1: Debt | FY2025: 500 | FY2024: 550"
    )
    ev = _make_evidence(text, source_id="e2a1-ident-heading", chunk_index=13, page_number=28)
    windows = build_window_2_windows(ev)

    for w in windows:
        has_t1 = "Revenue" in w.text or "Operating Income" in w.text
        has_t2 = "Cash" in w.text or "Debt" in w.text
        assert not (has_t1 and has_t2), f"Heading-separated identical-schema tables merged: {w.text!r}"


@pytest.mark.parametrize(
    "caption",
    ["[Table: Financial Summary] ", ""],
    ids=["identical_repeated_caption", "missing_caption"],
)
def test_e2a1_identical_schema_adjacent_tables_without_separator_limitation(caption: str) -> None:
    # Documented limitation: with identical normalized headers, identical/repeated
    # (or missing) captions, no blank line, and no intervening heading/boundary line,
    # the extracted text contains zero structural signal distinguishing two adjacent
    # tables from one contiguous table. Cases 1 and 2 group them conservatively
    # without inventing semantic heuristics on row labels.
    text = (
        f"{caption}Col1: Revenue | FY2025: 1,200 | FY2024: 1,000\n"
        f"{caption}Col1: Operating Income | FY2025: 400 | FY2024: 320\n"
        f"{caption}Col1: Cash | FY2025: 900 | FY2024: 800\n"
        f"{caption}Col1: Debt | FY2025: 500 | FY2024: 550"
    )
    ev = _make_evidence(text, source_id="e2a1-ident-nosep", chunk_index=14, page_number=29)
    windows = build_window_2_windows(ev)

    assert any(w.sentence_indices == (0, 1, 2, 3) for w in windows)
    assert all(w.parent_evidence_id == ev.evidence_id for w in windows)


