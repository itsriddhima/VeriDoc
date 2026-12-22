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

    assert len(windows) == 2
    assert [w.sentence_indices for w in windows] == [(0,), (1,)]
    assert all(not w.is_overlapping for w in windows)
    assert "Annual" in windows[0].text
    assert "Sick" not in windows[0].text
    assert "Sick" in windows[1].text
    assert "Annual" not in windows[1].text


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

    row_windows = [
        w
        for w in windows
        if any(
            tier in w.text
            for tier in ("0 to 2 years", "3 to 5 years", "6 to 9 years", "10+ years")
        )
    ]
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
