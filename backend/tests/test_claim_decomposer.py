"""Tests for conservative atomic claim decomposition."""

import pytest

from app.services.claim_decomposer import decompose_sentence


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
