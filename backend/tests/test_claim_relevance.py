"""Unit tests for claim_relevance pre-NLI gate and window focusing."""

from __future__ import annotations

from app.services.claim_relevance import RelevanceReason, assess_windows
from app.services.evidence_windowing import EvidenceWindow


def _make_window(
    window_id: str,
    text: str,
    *,
    sentence_indices: tuple[int, ...] = (0,),
    page_number: int = 1,
    chunk_index: int = 0,
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=window_id,
        parent_evidence_id=f"ev-{window_id}",
        source_type="pdf",
        source_id="00000000-0000-0000-0000-000000000001",
        chunk_index=chunk_index,
        sentence_indices=sentence_indices,
        text=text,
        strategy="window_2",
        is_overlapping=False,
        retrieval_score=0.8,
        locator_type="page",
        locator={"page_number": page_number},
    )


def test_inline_section_heading_is_split_and_unrelated_section_dropped():
    claim = "No single customer accounted for more than 4.8% of total revenue in FY2025."
    win = _make_window(
        "w1",
        "No single customer accounted for more than 4.8% of total revenue in FY2025. "
        "6.2 Fiscal Year 2026 Financial Guidance\n"
        "Management projects operating margin between 22.0% and 23.0% next year.",
        sentence_indices=(0, 1),
        page_number=6,
    )
    results = assess_windows(claim, [win])
    assert len(results) == 1
    rel = results[0]
    assert rel.relevant is True
    assert rel.reason is RelevanceReason.RELEVANT
    assert "4.8%" in rel.nli_window.text
    assert "22.0%" not in rel.nli_window.text


def test_ubiquitous_header_entity_does_not_admit_unrelated_passage():
    claim = "No single customer accounted for more than 4.8% of VerveMetrics total revenue in FY2025."
    header = "VERVEMETRICS HOLDINGS CORP. Annual Report — FY2025\nPage 1\n"
    windows = [
        _make_window("w1", header + "Office lease obligations renew annually.", page_number=1, chunk_index=0),
        _make_window("w2", header + "Board committees meet quarterly in Boston.", page_number=2, chunk_index=1),
        _make_window("w3", header + "Cybersecurity audits are conducted twice yearly.", page_number=3, chunk_index=2),
        _make_window("w4", header + "No single customer accounted for more than 4.8% of total revenue in FY2025.", page_number=6, chunk_index=3),
    ]
    results = assess_windows(claim, windows)
    assert results[0].relevant is False
    assert results[1].relevant is False
    assert results[2].relevant is False
    assert results[3].relevant is True
    assert results[3].window.locator == {"page_number": 6}


def test_contradictory_evidence_with_mismatched_number_is_retained():
    claim = "Full-Time employees receive 160 hours of annual PTO during their first year of service."
    win = _make_window(
        "w1",
        "Full-Time employees with 0 to 2 years of service receive 120 hours of annual PTO.",
        page_number=4,
    )
    results = assess_windows(claim, [win])
    assert results[0].relevant is True


def test_page_furniture_only_window_is_rejected():
    claim = "Primary caregivers receive 16 weeks of paid parental leave."
    win = _make_window(
        "w1",
        "KESTREL ROBOTICS, INC. Employee Handbook — 2026\nConfidential Page 4",
        page_number=4,
    )
    results = assess_windows(claim, [win])
    assert results[0].relevant is False
    assert results[0].reason is RelevanceReason.PAGE_FURNITURE_ONLY


def test_idf_weighting_downweights_document_common_entity_and_year():
    """Regression for VM-S3: common entity + year below 50% df must not admit unrelated windows."""
    claim = (
        "No single customer accounted for more than 4.8% of VerveMetrics' "
        "total revenue in FY2025."
    )
    # Construct 8 sentences where VerveMetrics (3/8 = 37.5%) and FY2025 (3/8 = 37.5%)
    # stay below the 50% ubiquity cliff yet should be strongly down-weighted by IDF.
    windows = [
        _make_window(
            "w1",
            "VerveMetrics expanded its office lease obligations in FY2025 revenue planning.",
            page_number=1,
            chunk_index=0,
        ),
        _make_window(
            "w2",
            "VerveMetrics reported strong FY2025 total revenue growth across EMEA.",
            page_number=2,
            chunk_index=1,
        ),
        _make_window(
            "w3",
            "VerveMetrics FY2025 cybersecurity audit passed with zero findings.",
            page_number=3,
            chunk_index=2,
        ),
        _make_window("w4", "Board committees met quarterly to review governance charters.", page_number=4, chunk_index=3),
        _make_window("w5", "Internal controls were evaluated under COSO standards.", page_number=4, chunk_index=4),
        _make_window("w6", "Depreciation uses the straight-line method over asset life.", page_number=5, chunk_index=5),
        _make_window("w7", "Goodwill is tested annually for impairment indicators.", page_number=5, chunk_index=6),
        _make_window(
            "w8",
            "No single customer accounted for more than 4.8% of total revenue in FY2025.",
            page_number=6,
            chunk_index=7,
        ),
    ]
    results = assess_windows(claim, windows)
    assert results[0].relevant is False
    assert results[1].relevant is False
    assert results[2].relevant is False
    assert results[7].relevant is True
    assert results[7].window.locator == {"page_number": 6}


def test_strict_subset_neighbour_sentence_dropped_during_focus():
    """Regression for SB-S3: drop t-test neighbour sharing only a subset of anchors."""
    claim = (
        "High-performance liquid chromatography showed that CascPET-4M-DS produced "
        "89.2% TPA and 2.2% MHET relative to theoretical monomer yield after 14 hours "
        "on amorphous film, with no detectable BHET (<0.1%)."
    )
    win = _make_window(
        "w1",
        "Differences between CascPET-4M and CascPET-4M-DS on amorphous film were "
        "statistically significant (two-tailed Student's t-test, p = 0.004). "
        "High-performance liquid chromatography (HPLC) revealed that CascPET-4M-DS "
        "produced 89.2% TPA and 2.2% MHET relative to theoretical monomer yield after "
        "14 hours on amorphous film.",
        sentence_indices=(0, 1),
        page_number=3,
    )
    results = assess_windows(claim, [win])
    assert results[0].relevant is True
    assert "89.2% TPA" in results[0].nli_window.text
    assert "t-test" not in results[0].nli_window.text


def test_strict_subset_with_negation_cue_is_preserved():
    """Safety invariant: never drop a subset sentence that contains an exception/negation."""
    claim = (
        "Employees at Kestrel Robotics receive full health insurance starting "
        "on the first day of the calendar month."
    )
    win = _make_window(
        "w1",
        "Employees at Kestrel Robotics receive full health insurance starting "
        "on the first day of the calendar month. "
        "Contractors at Kestrel Robotics are not eligible for health insurance.",
        sentence_indices=(0, 1),
        page_number=2,
    )
    results = assess_windows(claim, [win])
    assert results[0].relevant is True
    assert "not eligible" in results[0].nli_window.text
