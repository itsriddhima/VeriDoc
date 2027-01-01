"""Unit tests for claim_relevance pre-NLI gate and window focusing."""

from __future__ import annotations

from app.services.claim_relevance import (
    ENTITY_WEIGHT,
    FINANCIAL_NUMBER_WEIGHT,
    NUMBER_WEIGHT,
    RelevanceReason,
    _sentence_df,
    assess_windows,
    build_claim_anchors,
    extract_issuer_terms,
)
from app.services.evidence_windowing import EvidenceWindow


def _make_window(
    window_id: str,
    text: str,
    *,
    sentence_indices: tuple[int, ...] = (0,),
    page_number: int = 1,
    chunk_index: int = 0,
    source_id: str = "00000000-0000-0000-0000-000000000001",
    source_type: str = "pdf",
) -> EvidenceWindow:
    return EvidenceWindow(
        window_id=window_id,
        parent_evidence_id=f"ev-{window_id}",
        source_type=source_type,
        source_id=source_id,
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


# ---------------------------------------------------------------------------
# E2-B1: B1-A Source-aware issuer normalization & possessive handling
# ---------------------------------------------------------------------------


def test_b1a_extract_issuer_terms_excludes_legal_suffixes():
    assert extract_issuer_terms("Texas Instruments Incorporated") == frozenset(
        {"texa", "instrument"}
    )
    assert extract_issuer_terms("Datadog, Inc.") == frozenset({"datadog"})
    # "Acme" stems to "acm" under the module's deterministic suffix stripper.
    assert extract_issuer_terms("Acme Holdings Corporation") == frozenset({"acm"})
    assert extract_issuer_terms("") == frozenset()


def test_b1a_possessive_issuer_entity_weighting_is_consistent():
    """Possessive ``'s`` / curly ``’s`` must not suppress entity lookahead at pos 0."""
    ascii_anchors = build_claim_anchors(
        "Datadog's GAAP net income increased in fiscal year 2025 compared to fiscal year 2024."
    )
    curly_anchors = build_claim_anchors(
        "Datadog’s GAAP net income increased in fiscal year 2025 compared to fiscal year 2024."
    )
    plain_anchors = build_claim_anchors(
        "Datadog GAAP net income increased in fiscal year 2025 compared to fiscal year 2024."
    )
    assert ascii_anchors.terms["datadog"] == ENTITY_WEIGHT
    assert curly_anchors.terms["datadog"] == ENTITY_WEIGHT
    assert plain_anchors.terms["datadog"] == ENTITY_WEIGHT

    # Lowercase word after possessive at pos 0 remains WORD_WEIGHT.
    generic = build_claim_anchors("Company's revenue increased in 2025.")
    assert generic.terms["company"] == 1.0


def test_b1a_source_isolated_issuer_normalization_drops_ng15_and_retains_txn06():
    """RW-TXN-06 & NG-15: issuer-only snippet rejected; capex comparison retained."""
    claim = (
        "Texas Instruments' capital expenditures increased in 2025 compared with 2024."
    )
    gold = _make_window(
        "gold",
        "Capital expenditures were $4.55 billion compared with $4.82 billion in 2024 "
        "and were primarily for semiconductor manufacturing equipment and facilities.",
        page_number=28,
        chunk_index=0,
    )
    ng15 = _make_window(
        "ng15",
        "Company: Texas Instruments Incorporated 17.3 157.6 * Trailing four-quarter "
        "revenue and market capitalization is as reported by Seeking Alpha on January 2, 2026.",
        page_number=100,
        chunk_index=1,
    )
    filler = [
        _make_window(f"f{i}", f"Segment operating note {i} for 2025 and 2024.", chunk_index=i + 2)
        for i in range(6)
    ]

    without_issuer = assess_windows(claim, [gold, ng15, *filler])
    assert without_issuer[0].relevant is False
    # Issuer-only snippet retains high overlap on issuer anchors when unscoped.
    assert "texa" in without_issuer[1].matched_terms
    assert "instrument" in without_issuer[1].matched_terms

    with_issuer = assess_windows(
        claim,
        [gold, ng15, *filler],
        source_issuer="Texas Instruments Incorporated",
    )
    assert with_issuer[0].relevant is True
    assert with_issuer[0].coverage >= 0.5
    assert with_issuer[1].relevant is False
    assert with_issuer[1].reason is RelevanceReason.NO_ANCHOR_OVERLAP
    assert with_issuer[1].coverage == 0.0


def test_b1a_ambiguous_or_multi_source_preserves_issuer_discrimination():
    """When source identity spans multiple sources or is absent, keep issuer anchors."""
    claim = (
        "Texas Instruments' capital expenditures increased in 2025 compared with 2024."
    )
    win_a = _make_window(
        "a",
        "Company: Texas Instruments Incorporated 17.3 157.6 market capitalization.",
        source_id="00000000-0000-0000-0000-00000000000a",
        chunk_index=0,
    )
    win_b = _make_window(
        "b",
        "Company: Other Semiconductor Corp 12.1 44.0 market capitalization.",
        source_id="00000000-0000-0000-0000-00000000000b",
        chunk_index=1,
    )
    res_multi = assess_windows(
        claim,
        [win_a, win_b],
        source_issuer="Texas Instruments Incorporated",
    )
    # Issuer tokens MUST remain active when multiple sources are evaluated together.
    assert "texa" in res_multi[0].matched_terms
    assert "instrument" in res_multi[0].matched_terms
    assert "texa" in res_multi[1].missing_terms

    # Absent source_issuer behaves identically.
    res_none = assess_windows(claim, [win_a], source_issuer=None)
    assert "texa" in res_none[0].matched_terms


# ---------------------------------------------------------------------------
# E2-B1: B1-B Numerical anchor calibration
# ---------------------------------------------------------------------------


def test_b1b_financial_quantities_outweigh_calendar_years_and_small_ints():
    anchors = build_claim_anchors(
        "For the fiscal year ended July 25, 2026, Cisco generated $14,177 million "
        "in cash flow and subtracted $1,410 million, resulting in $12,767 million."
    )
    assert anchors.terms["#14177"] == FINANCIAL_NUMBER_WEIGHT
    assert anchors.terms["#1410"] == FINANCIAL_NUMBER_WEIGHT
    assert anchors.terms["#12767"] == FINANCIAL_NUMBER_WEIGHT
    assert anchors.terms["#2026"] == NUMBER_WEIGHT
    assert anchors.terms["#25"] == NUMBER_WEIGHT


def test_b1b_single_coincidental_number_is_rejected():
    claim = (
        "During 2025, Texas Instruments paid $4,999 million in dividends "
        "and spent $1,477 million on stock repurchases."
    )
    coincidental = _make_window(
        "c1",
        "The facility lease schedule lists square footage of 4,999 units across regional offices.",
        page_number=72,
    )
    res = assess_windows(
        claim,
        [coincidental],
        source_issuer="Texas Instruments Incorporated",
    )
    assert res[0].relevant is False


def test_b1b_txn01_and_txn04_multiple_exact_financial_matches_retained():
    claim_txn01 = (
        "In 2025, Texas Instruments reported GAAP cash flow from operations of $7,153 million, "
        "deducted $4,550 million in capital expenditures, and added $335 million in proceeds "
        "from CHIPS Act incentives to arrive at non-GAAP free cash flow of $2,938 million."
    )
    gold_txn01 = _make_window(
        "t1",
        "Cash flow from operations (GAAP): $7,153 | Capital expenditures: (4,550) | "
        "Proceeds from CHIPS Act incentives: 335 | Free cash flow (non-GAAP): $2,938",
        page_number=29,
    )
    res01 = assess_windows(
        claim_txn01,
        [gold_txn01],
        source_issuer="Texas Instruments Incorporated",
    )
    assert res01[0].relevant is True
    assert {"#7153", "#4550", "#335", "#2938"}.issubset(set(res01[0].matched_terms))

    claim_txn04 = (
        "During 2025, Texas Instruments paid $4,999 million in dividends "
        "and spent $1,477 million on stock repurchases."
    )
    gold_txn04 = _make_window(
        "t4",
        "Dividends paid | For Years Ended December: (4,999) | Stock repurchases | "
        "For Years Ended December: (1,477)",
        page_number=35,
    )
    res04 = assess_windows(
        claim_txn04,
        [gold_txn04],
        source_issuer="Texas Instruments Incorporated",
    )
    assert res04[0].relevant is True
    assert {"#4999", "#1477"}.issubset(set(res04[0].matched_terms))


# ---------------------------------------------------------------------------
# E2-B1: B1-C Table-caption-aware document frequency
# ---------------------------------------------------------------------------


def test_b1c_repeated_table_caption_does_not_make_anchors_ubiquitous():
    """RW-CSCO-01: repeated [Table: ...] caption prefixes count at most once in DF."""
    prefix = (
        "Cash Flow from Operating Activities to Free Cash Flow (In millions, except percentages) "
        "[Table: Cash Flow from Operating Activities to Free Cash Flow] Fiscal Year Ended: "
    )
    rows = [
        _make_window(
            "r1",
            prefix + "Cash Flow from Operating Activities | Col3: $ | July 25, 2026: 14,177",
            page_number=17,
            chunk_index=0,
        ),
        _make_window(
            "r2",
            prefix + "Capital Expenditures* | July 25, 2026: (1,410)",
            page_number=17,
            chunk_index=1,
        ),
        _make_window(
            "r3",
            prefix + "Free Cash Flow-Non-GAAP | Col3: $ | July 25, 2026: 12,767",
            page_number=17,
            chunk_index=2,
        ),
        _make_window(
            "r4",
            prefix + "Capital Returned to Shareholders | Col3: $ | July 25, 2026: 12,659",
            page_number=17,
            chunk_index=3,
        ),
        _make_window(
            "r5",
            prefix + "Free Cash Flow Returned to Shareholders | July 25, 2026: 99%",
            page_number=17,
            chunk_index=4,
        ),
        _make_window(
            "r6",
            prefix + "Dividends Paid | July 25, 2026: (6,541)",
            page_number=17,
            chunk_index=5,
        ),
    ]
    df, n_sentences = _sentence_df(rows)
    assert n_sentences == 6
    # Caption-only repeated terms (fiscal, july, #2026, #25, end) must NOT be counted 6/6.
    assert df.get("fiscal", 0) < 3
    assert df.get("july", 0) < 3
    assert df.get("#2026", 0) < 3
    assert df.get("#25", 0) < 3

    claim = (
        "For the fiscal year ended July 25, 2026, Cisco generated $14,177 million "
        "in cash flow from operating activities and subtracted $1,410 million in "
        "capital expenditures, resulting in non-GAAP free cash flow of $12,767 million."
    )
    combined = _make_window(
        "combined",
        rows[0].text + " " + rows[1].text + " " + rows[2].text,
        page_number=17,
        chunk_index=6,
    )
    res = assess_windows(
        claim,
        [*rows, combined],
        source_issuer="Cisco Systems, Inc.",
    )
    assert res[-1].relevant is True
    assert {"#14177", "#1410", "#12767"}.issubset(set(res[-1].matched_terms))


def test_b1c_ordinary_prose_document_frequency_is_preserved():
    windows = [
        _make_window(f"p{i}", f"Alpha report discusses quarterly governance item {i}.", chunk_index=i)
        for i in range(6)
    ]
    df, n_sentences = _sentence_df(windows)
    assert n_sentences == 6
    assert df["alpha"] == 6
    assert df["report"] == 6
    assert df["quarterly"] == 6
    # "governance" stems to "governanc" under the module's deterministic suffix stripper.
    assert df["governanc"] == 6


# ---------------------------------------------------------------------------
# E2-B1: Protected non-gold rejections & honest out-of-scope targets
# ---------------------------------------------------------------------------


def test_protected_non_gold_ng01_numeric_less_header_and_ng16_quote_rejected():
    # NG-01 style: numeric-less header for a claim requiring specific financial quantities.
    claim_num = (
        "During 2025, Texas Instruments paid $4,999 million in dividends "
        "and spent $1,477 million on stock repurchases."
    )
    header = _make_window("hdr", "Consolidated Statements of Cash Flows — Dividends and Repurchases", page_number=35)
    assert assess_windows(claim_num, [header], source_issuer="Texas Instruments Incorporated")[0].relevant is False

    # NG-06 style: wrong financial metric (revenue vs billings) with missing claim quantities.
    claim_billings = (
        "Fortinet's total billings increased 16% in 2025 compared to 2024, "
        "reaching $7.55 billion non-GAAP versus $6.53 billion in 2024."
    )
    rev_summary = _make_window(
        "rev",
        "Total revenue was $6.80 billion in 2025, an increase of 14% compared to $5.96 billion in 2024.",
        page_number=65,
    )
    assert assess_windows(claim_billings, [rev_summary], source_issuer="Fortinet, Inc.")[0].relevant is False

    # NG-16 style: executive quote without the claimed specific return figures.
    claim_csco02 = (
        "In fiscal 2026, Cisco returned $12,659 million in capital to shareholders, "
        "representing 99% of non-GAAP free cash flow."
    )
    quote = _make_window(
        "q",
        "Capital allocation Dividends paid per share In fiscal 2026, Cisco achieved its "
        "highest productivity metrics in 30 years measured by revenue and operating margin.",
        page_number=7,
    )
    assert assess_windows(claim_csco02, [quote], source_issuer="Cisco Systems, Inc.")[0].relevant is False


def test_ddog05_and_ddog06_remain_honestly_gated_without_semantic_rules():
    """Verify E2-B1 does not force semantic/equivalence claims to pass via hacks."""
    claim_05 = (
        "Datadog's GAAP net income increased in fiscal year 2025 compared to fiscal year 2024."
    )
    gold_05 = _make_window(
        "d5",
        "We have generated net income of $107.7 million, $183.7 million and $48.6 million "
        "for the fiscal years ended December 31, 2025, 2024 and 2023, respectively.",
        page_number=50,
    )
    res_05 = assess_windows(claim_05, [gold_05], source_issuer="Datadog, Inc.")
    # With only 1 window (below MIN_SENTENCES_FOR_UBIQUITY=6) there is no IDF down-weighting;
    # with the realistic multi-window candidate set, missing 'gaap', 'compared', 'increased'
    # keeps coverage at 0.4000 (< 0.50).
    filler_05 = [
        _make_window(f"d5f{i}", f"Segment disclosure note {i} for 2025 and 2024.", chunk_index=i + 1)
        for i in range(6)
    ]
    res_05_set = assess_windows(claim_05, [gold_05, *filler_05], source_issuer="Datadog, Inc.")
    assert res_05_set[0].relevant is False
    assert res_05[0].missing_terms == ("compar", "gaap", "increas")

    claim_06 = (
        "Customers generally require Datadog's professional services to implement its products, "
        "and professional services revenue has been a material portion of total revenue."
    )
    gold_06 = _make_window(
        "d6",
        "Professional services are generally not required for the implementation of our products "
        "and revenue from such services has been immaterial to date.",
        page_number=50,
    )
    filler_06 = [
        _make_window(
            f"d6f{i}",
            f"Customer subscription note {i} for {'product ' if i < 3 else ''}platform usage.",
            chunk_index=i + 1,
        )
        for i in range(6)
    ]
    res_06_set = assess_windows(claim_06, [gold_06, *filler_06], source_issuer="Datadog, Inc.")
    # With IDF on the multi-window set, missing 'material' (vs 'immaterial'), 'implement'
    # (vs 'implementation'), 'portion', and 'total' keeps coverage below 0.50.
    assert res_06_set[0].relevant is False
    assert {"material", "implement", "portion", "total"}.issubset(set(res_06_set[0].missing_terms))


# ---------------------------------------------------------------------------
# E2-D1: D1-A Table-row boundary preservation in _focus_window
# ---------------------------------------------------------------------------


def test_d1a_rw_ftnt01_adjacent_table_rows_stay_newline_separated():
    """Exact RW-FTNT-01 pattern: retained table rows remain separate logical lines."""
    from app.services.claim_relevance import _focus_window

    claim = (
        "For the year ended December 31, 2025, Fortinet reported net cash provided "
        "by operating activities of $2,590.6 million and non-GAAP free cash flow of $2,211.8 million."
    )
    row_billings = (
        "Col1: Billings (non-GAAP) . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . $ | "
        "Year Ended or As of December 31,: 7,553.7 | Col3: $ 6,532.5 | Col4: $ 6,399.5"
    )
    row_ocf = (
        "Col1: Net cash provided by operating activities . . . . . . . . . . . . . . . . . $ | "
        "Year Ended or As of December 31,: 2,590.6 | Col3: $ 2,258.1 | Col4: $ 1,935.5"
    )
    win = _make_window(
        "win_ftnt01",
        f"Unrelated office lease footnote.\n{row_billings}\n{row_ocf}",
        sentence_indices=(0, 1, 2),
        page_number=68,
        chunk_index=487,
    )
    focused, dropped = _focus_window(
        win, win.text, build_claim_anchors(claim).terms, furniture_removed=False
    )
    assert focused is not None
    assert dropped == (0,)
    assert focused.sentence_indices == (1, 2)
    assert focused.parent_evidence_id == win.parent_evidence_id
    assert focused.locator == win.locator
    lines = focused.text.splitlines()
    assert lines == [row_billings, row_ocf]
    assert "7,553.7" in lines[0] and "2,590.6" not in lines[0]
    assert "2,590.6" in lines[1] and "7,553.7" not in lines[1]


def test_d1a_mixed_prose_and_table_preserves_table_boundaries_and_prose_spacing():
    """Prose-prose joins with space; any boundary touching a table row uses newline."""
    from app.services.claim_relevance import _focus_window

    claim = "Revenue was $100 million and operating income was $20 million in 2025."
    win = _make_window(
        "win_mixed",
        "Introductory revenue summary for 2025. "
        "Additional prose context reported in millions on operating income. "
        "Unrelated lease footnote about vehicles.\n"
        "Col1: Revenue | Col2: $100 | Col3: $90\n"
        "Col1: Operating income | Col2: $20 | Col3: $15",
        sentence_indices=(0, 1, 2, 3, 4),
        page_number=10,
    )
    focused, dropped = _focus_window(
        win, win.text, build_claim_anchors(claim).terms, furniture_removed=False
    )
    assert focused is not None
    assert 2 in dropped
    lines = focused.text.splitlines()
    assert lines == [
        "Introductory revenue summary for 2025. Additional prose context reported in millions on operating income.",
        "Col1: Revenue | Col2: $100 | Col3: $90",
        "Col1: Operating income | Col2: $20 | Col3: $15",
    ]


def test_d1a_empty_or_dropped_rows_do_not_create_malformed_separators():
    """Dropping middle or trailing empty rows never leaves blank or double separators."""
    from app.services.claim_relevance import _focus_window, _join_kept_parts

    assert _join_kept_parts(["", "  ", "Col1: A | Col2: 1", "", "Col1: B | Col2: 2", " "]) == (
        "Col1: A | Col2: 1\nCol1: B | Col2: 2"
    )
    assert _join_kept_parts(["Sentence one.", "  ", "Sentence two."]) == (
        "Sentence one. Sentence two."
    )

    claim = "Dividends paid were 4,999 and stock repurchases were 1,477."
    win = _make_window(
        "win_txn04",
        "Consolidated Statements of Cash Flows: Dividends paid | For Years Ended December: (4,999) | Col5: (4,795)\n"
        "Col1: Depreciation | Col2: (123)\n"
        "Consolidated Statements of Cash Flows: Stock repurchases | For Years Ended December: (1,477) | Col5: (929)",
        sentence_indices=(0, 1, 2),
        page_number=35,
        chunk_index=174,
    )
    focused, dropped = _focus_window(
        win, win.text, build_claim_anchors(claim).terms, furniture_removed=False
    )
    assert focused is not None
    assert dropped == (1,)
    assert "\n\n" not in focused.text
    assert focused.text.startswith("Consolidated Statements of Cash Flows: Dividends paid")
    assert focused.text.endswith("Col5: (929)")
    assert len(focused.text.splitlines()) == 2


# ---------------------------------------------------------------------------
# E2-D1.1: Conservative table-boundary detection in _is_table_row_text
# ---------------------------------------------------------------------------


def test_e2d11_is_table_row_text_supported_formats_and_prose_exclusions():
    from app.services.claim_relevance import _is_table_row_text

    # Supported structured formats.
    assert _is_table_row_text("Col1: Revenue | Col2: $1,234 | Col3: $1,100") is True
    assert _is_table_row_text("Total revenue\t$1,234\t$1,100") is True
    assert _is_table_row_text("Total revenue    $1,234    $1,100") is True
    assert _is_table_row_text("Operating income   2,590.6   2,258.1   1,935.5") is True
    assert _is_table_row_text("Metric   FY2025   FY2024") is True
    assert _is_table_row_text("Deferred revenue     29,781") is True
    assert _is_table_row_text("Col1: Total revenue  $1,234") is True
    assert _is_table_row_text("Col1: Deferred revenue") is True
    assert _is_table_row_text("[Table: RPO] Col1: Deferred revenue  29,781") is True

    # Ordinary prose (including multiple spaces) must stay non-table.
    assert _is_table_row_text("This is ordinary prose.  With two spaces after a period.") is False
    assert _is_table_row_text("The company reported strong growth   during fiscal year 2025.") is False
    assert _is_table_row_text("The board  approved the plan  on Tuesday") is False
    assert _is_table_row_text("Note: Revenue increased   $100   in 2025") is False
    assert _is_table_row_text("In 2025  we earned  $100 million") is False
    assert _is_table_row_text("Primary color: blue   secondary color: green") is False


def test_e2d11_join_kept_parts_mixed_prose_and_all_row_formats():
    from app.services.claim_relevance import _join_kept_parts

    joined = _join_kept_parts([
        "Introductory revenue summary.  With a double space.",
        "Additional prose context.",
        "Total revenue    $1,234    $1,100",
        "Operating income\t$200\t$180",
        "Col1: Net income  $150",
        "Col1: Cash | Col2: $900",
        "Closing prose commentary.",
    ])
    assert joined.splitlines() == [
        "Introductory revenue summary.  With a double space. Additional prose context.",
        "Total revenue    $1,234    $1,100",
        "Operating income\t$200\t$180",
        "Col1: Net income  $150",
        "Col1: Cash | Col2: $900",
        "Closing prose commentary.",
    ]

