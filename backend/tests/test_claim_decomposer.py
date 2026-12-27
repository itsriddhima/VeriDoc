"""Tests for conservative atomic claim decomposition."""

import pytest

from app.services.claim_decomposer import (
    _has_unresolved_coordination,
    analyze_sentence,
    decompose_sentence,
)


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "the council approved the budget, and the board funded the project.",
            [
                "the council approved the budget.",
                "the board funded the project.",
            ],
        ),
        (
            "alice johnson approved the budget, and bob lee funded the project.",
            [
                "alice johnson approved the budget.",
                "bob lee funded the project.",
            ],
        ),
        (
            "The company launched the product, and the agency funded "
            "the project.",
            [
                "The company launched the product.",
                "the agency funded the project.",
            ],
        ),
        (
            "The company acquired the startup, and the board approved "
            "the merger.",
            [
                "The company acquired the startup.",
                "the board approved the merger.",
            ],
        ),
        (
            "The company did not acquire the startup, and the board approved "
            "the merger.",
            [
                "The company did not acquire the startup.",
                "the board approved the merger.",
            ],
        ),
        (
            "The council did not approve the budget, and the board did not fund "
            "the project.",
            [
                "The council did not approve the budget.",
                "the board did not fund the project.",
            ],
        ),
        (
            "The council approved the budget in 2024, and the board funded "
            "the project with $2.5 million.",
            [
                "The council approved the budget in 2024.",
                "the board funded the project with $2.5 million.",
            ],
        ),
        (
            "The council approved the budget, and the board funded the project!",
            [
                "The council approved the budget!",
                "the board funded the project!",
            ],
        ),
        (
            "The council approved the budget, and the board funded the project?",
            [
                "The council approved the budget?",
                "the board funded the project?",
            ],
        ),
    ],
)
def test_splits_explicit_factual_clauses_and_normalizes_punctuation(sentence, expected):
    assert decompose_sentence(sentence) == expected


@pytest.mark.parametrize(
    "sentence",
    [
        "The council approved the budget and funded the project.",
        "The sky is blue and clear.",
        "The sky is blue, and clear.",
        "The team bought printers, laptops, and monitors.",
        "The council approved the budget, and funded the project.",
        "The committee's findings, and the agency's warnings.",
        "The company's rise, and the agency's decline.",
        "The successful proposal, and the dangerous plan.",
        "The council plans to approve the budget, and the board funded "
        "the project.",
        "If the council approves the budget, the board funds the project, "
        "and the team begins construction.",
        "The board funded the project because the council approved the budget, "
        "and the team completed construction.",
        "The shipment arrived late, and as a result, production stopped.",
        "The council approved the budget, and although the board funded the "
        "project, the team began construction.",
        "India became independent in 1947 and adopted its constitution in 1950.",
        "The council approved the budget, and the board funded the project, "
        "and the team began construction.",
    ],
)
def test_preserves_ambiguous_or_non_independent_coordination(sentence):
    assert decompose_sentence(sentence) == [sentence]


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        (
            "The company has operated since 2020, and the agency funded "
            "the project.",
            [
                "The company has operated since 2020.",
                "the agency funded the project.",
            ],
        ),
        (
            "The company has served as a supplier, and the agency funded "
            "the project.",
            [
                "The company has served as a supplier.",
                "the agency funded the project.",
            ],
        ),
        (
            "The manager who joined in 2020 approved the budget, and the "
            "board funded it.",
            [
                "The manager who joined in 2020 approved the budget.",
                "the board funded it.",
            ],
        ),
        (
            "The manager, who joined the company, approved the budget, and "
            "the board funded it.",
            [
                "The manager, who joined the company, approved the budget.",
                "the board funded it.",
            ],
        ),
        (
            "The board had a report, which was published in 2024, and the "
            "agency funded the project.",
            [
                "The board had a report, which was published in 2024.",
                "the agency funded the project.",
            ],
        ),
    ],
)
def test_dependency_words_alone_do_not_block_clear_splits(sentence, expected):
    assert decompose_sentence(sentence) == expected


@pytest.mark.parametrize("sentence", ["", " ", "The result is final."])
def test_does_not_invent_claims(sentence):
    expected = [sentence] if sentence.strip() else []
    assert decompose_sentence(sentence) == expected


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        # Kestrel Robotics parental leave regression (numerical + percentage + contrastive while).
        (
            "Primary caregivers receive 16 weeks of 100% paid leave, while "
            "secondary caregivers receive 8 weeks of 100% paid leave.",
            [
                "Primary caregivers receive 16 weeks of 100% paid leave.",
                "secondary caregivers receive 8 weeks of 100% paid leave.",
            ],
        ),
        # Contrastive whereas clause.
        (
            "Primary caregivers receive 16 weeks of paid leave, whereas "
            "secondary caregivers receive 8 weeks of paid leave.",
            [
                "Primary caregivers receive 16 weeks of paid leave.",
                "secondary caregivers receive 8 weeks of paid leave.",
            ],
        ),
        # Contrastive while with negation polarity contrast.
        (
            "Full-time employees receive paid parental leave, while "
            "contractors do not receive paid parental leave.",
            [
                "Full-time employees receive paid parental leave.",
                "contractors do not receive paid parental leave.",
            ],
        ),
        # Contrastive but clause with explicit subjects and predicates.
        (
            "Full-time employees receive dental benefits, but "
            "contractors do not receive dental benefits.",
            [
                "Full-time employees receive dental benefits.",
                "contractors do not receive dental benefits.",
            ],
        ),
    ],
)
def test_splits_contrastive_independent_clauses(sentence, expected):
    assert decompose_sentence(sentence) == expected


@pytest.mark.parametrize(
    "sentence",
    [
        # Temporal while with progressive tense must not split.
        "The board approved the budget, while the team was completing the audit.",
        # Temporal/simultaneous while with unrelated predicates and no polarity contrast.
        "The shipment arrived late, while production stopped.",
        # Sentence-initial dependent while clause.
        "While the council approved the budget, the board funded the project.",
        # Missing subject in right clause (shared subject).
        "Primary caregivers receive 16 weeks of leave, while receiving 100% pay.",
        "Full-time staff receive dental benefits, but do not receive vision benefits.",
        # Missing predicate in right clause.
        "Primary caregivers receive 16 weeks of paid leave, while secondary caregivers 8 weeks.",
        # Dependency cue inside left clause blocks split.
        "If primary caregivers receive 16 weeks, while secondary caregivers receive 8 weeks.",
    ],
)
def test_preserves_temporal_and_incomplete_contrastive_clauses(sentence):
    assert decompose_sentence(sentence) == [sentence]


def test_resolves_unambiguous_leading_pronouns_in_compound_claims():
    # KR-P1: possessive "their" with relative clause trimmed from antecedent
    kr_p1 = (
        "Full-Time Regular employees who have completed 30 days of service are "
        "eligible for the 401(k) plan, and their own salary deferrals are "
        "immediately 100% vested."
    )
    assert decompose_sentence(kr_p1) == [
        "Full-Time Regular employees who have completed 30 days of service are eligible for the 401(k) plan.",
        "Full-Time Regular employees' own salary deferrals are immediately 100% vested.",
    ]

    # KR-P2: subject pronoun "they"
    kr_p2 = (
        "All full-time Kestrel Robotics employees receive an annual $2,500 "
        "Learning & Development stipend, and they also receive 120 hours of "
        "annual PTO during their fourth year of service."
    )
    assert decompose_sentence(kr_p2) == [
        "All full-time Kestrel Robotics employees receive an annual $2,500 Learning & Development stipend.",
        "All full-time Kestrel Robotics employees also receive 120 hours of annual PTO during their fourth year of service.",
    ]

    # VM-P2: possessive "its" after leading temporal adverbial "In FY2025, "
    vm_p2 = (
        "In FY2025, VerveMetrics served 1,840 total enterprise customers, and "
        "its Net Revenue Retention decreased from 114% in FY2024 to 111% in FY2025."
    )
    assert decompose_sentence(vm_p2) == [
        "In FY2025, VerveMetrics served 1,840 total enterprise customers.",
        "VerveMetrics' Net Revenue Retention decreased from 114% in FY2024 to 111% in FY2025.",
    ]


def test_ambiguous_antecedent_stays_unsplit():
    # Coordinated subjects make "their" ambiguous -> must stay unsplit.
    ambig = (
        "Alice and Bob completed the project, and their report was approved."
    )
    assert decompose_sentence(ambig) == [ambig]


# ---------------------------------------------------------------------------
# P1 regression tests: _has_unresolved_coordination & analyze_sentence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        # 1. SB-S1 exact pattern (coordinated prepositional objects in leading participial phrase)
        (
            "In 10-liter continuous stirred-tank bioreactors operated at 68°C and pH 8.0, "
            "CascPET-4M-DS achieved 91.4% ± 1.8% conversion of post-consumer amorphous "
            "PET film into TPA within 14 hours."
        ),
        # 2. Coordinated prepositional objects
        "The reactor operated at 68°C and pH 8.0, achieving 91% conversion.",
        "The reactor operated at 68°C and pH 8.0, achieving 91% conversion within 14 hours.",
        "The reactor operated at 70°C and pH 8.0.",
        "The reactor operated at 68°C and, surprisingly, pH 8.0.",
        "The catalyst remained stable in aqueous buffer and organic solvent, achieving 90% yield.",
        "Under high pressure and low temperature; the material retained its elasticity.",
        # 3. Participial modifiers (parenthetical / embedded)
        "The reactor, operated at 70°C and pH 8.0, achieved 85% conversion.",
        "The sample, dried at 60°C and ground to powder, showed uniform porosity.",
        # 8. Existing limitation-negative cases (ordinary noun/adjective coordination)
        "Employees receive a meal break and two rest breaks.",
        "The agreement covers terms and conditions.",
        "The price ranged between $10 and $20.",
    ],
)
def test_non_clause_coordination_is_not_flagged_as_limitation(sentence):
    assert _has_unresolved_coordination(sentence) is False
    analysis = analyze_sentence(sentence)
    assert analysis.limitation is None


@pytest.mark.parametrize(
    "sentence",
    [
        # 4. Shared-subject coordinated predicates (two independently verifiable assertions)
        "The enzyme was purified and characterized.",
        # Parenthetical interruption immediately after unpunctuated coordinator
        "The enzyme was purified and, after additional processing, characterized.",
        "The council approved the budget and, after review, funded the project.",
        "Alice expanded the team and reduced quarterly burn.",
        "Alice expanded the team and reduced quarterly burn, saving $50k.",
        "The council approved the budget, and funded the project.",
        # Existing SB-S2 fixture (shared-subject coordinated predicates)
        "The four enzyme variants were expressed in E. coli BL21(DE3) cells and purified via Ni-NTA affinity chromatography to greater than 95% purity.",
        # 5. Genuine independent clauses (unsplit)
        "The enzyme was purified, and the researchers characterized its activity.",
        "Alice visited Rome while Bob stayed home.",
        "Dr. Anika Rao led the techno-economic modeling while Prof. Kenji Takahashi performed all HPLC product selectivity measurements.",
        # 7. Existing VM-P1 limitation-positive compound clause with internal comma after punctuated coordinator
        "VerveMetrics generated $94.1 million in operating cash flow during FY2025, and after subtracting $15.8 million in capital expenditures, its Free Cash Flow was $78.3 million.",
    ],
)
def test_genuine_unresolved_coordination_remains_flagged(sentence):
    assert _has_unresolved_coordination(sentence) is True
    analysis = analyze_sentence(sentence)
    assert analysis.limitation is not None


def test_compound_claims_requiring_decomposition_still_split_cleanly():
    # 6. Independent propositions that decompose cleanly into two atomic claims
    sentence = "The council approved the budget, and the board funded the project."
    assert _has_unresolved_coordination(sentence) is True
    analysis = analyze_sentence(sentence)
    assert analysis.claims == (
        "The council approved the budget.",
        "the board funded the project.",
    )
    assert analysis.limitation is None


@pytest.mark.parametrize("sentence", ["", "   ", ",", ", and ", "and"])
def test_analyze_sentence_empty_and_malformed_inputs(sentence):
    assert _has_unresolved_coordination(sentence) is False
    analysis = analyze_sentence(sentence)
    if not sentence.strip():
        assert analysis.claims == ()
    else:
        assert analysis.claims == (sentence,)
    assert analysis.limitation is None
