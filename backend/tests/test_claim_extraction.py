from app.services.claim_extraction import ClaimExtractionService


def test_extracts_multiple_sentences():
    service = ClaimExtractionService()

    result = service.extract(
        "India became independent in 1947. Delhi is its capital."
    )

    assert result.total_claims == 2
    assert [claim.text for claim in result.claims] == [
        "India became independent in 1947.",
        "Delhi is its capital.",
    ]


def test_preserves_original_offsets():
    service = ClaimExtractionService()
    response_text = "First sentence.  Second sentence."

    result = service.extract(response_text)

    for claim in result.claims:
        assert response_text[claim.start_char:claim.end_char] == claim.text


def test_preserves_compound_sentences():
    service = ClaimExtractionService()
    response_text = (
        "India became independent in 1947 "
        "and adopted its constitution in 1950."
    )

    result = service.extract(response_text)

    assert result.total_claims == 1
    assert result.claims[0].text == response_text


def test_handles_empty_whitespace_response():
    service = ClaimExtractionService()

    result = service.extract("   ")

    assert result.total_claims == 0
    assert result.claims == []


def test_claim_indexes_are_sequential():
    service = ClaimExtractionService()

    result = service.extract("First. Second. Third.")

    assert [claim.claim_index for claim in result.claims] == [0, 1, 2]


def test_extracts_single_claim_from_single_sentence():
    response_text = "The company approved the proposal."

    result = ClaimExtractionService().extract(response_text)

    assert result.total_claims == 1
    claim = result.claims[0]
    assert claim.text == "The company approved the proposal."
    assert claim.claim_index == 0
    assert (claim.start_char, claim.end_char) == (0, len(response_text))


def test_decomposes_sentence_and_keeps_original_sentence_offsets():
    response_text = (
        "The company launched its product, and the board approved the acquisition."
    )

    result = ClaimExtractionService().extract(response_text)

    assert result.total_claims == 2
    assert [claim.text for claim in result.claims] == [
        "The company launched its product.",
        "the board approved the acquisition.",
    ]
    assert [claim.claim_index for claim in result.claims] == [0, 1]
    assert {
        (claim.start_char, claim.end_char)
        for claim in result.claims
    } == {(0, len(response_text))}
    assert all(
        response_text[claim.start_char:claim.end_char] == response_text
        for claim in result.claims
    )


def test_indexes_and_offsets_continue_across_sentences():
    first_sentence = (
        "The company launched its product, and the board approved the acquisition."
    )
    second_sentence = "The agency funded the project."
    response_text = f"{first_sentence} {second_sentence}"

    result = ClaimExtractionService().extract(response_text)

    assert result.total_claims == 3
    assert [claim.claim_index for claim in result.claims] == [0, 1, 2]
    assert [claim.text for claim in result.claims] == [
        "The company launched its product.",
        "the board approved the acquisition.",
        second_sentence,
    ]
    assert {
        (claim.start_char, claim.end_char)
        for claim in result.claims[:2]
    } == {(0, len(first_sentence))}
    assert (
        result.claims[2].start_char,
        result.claims[2].end_char,
    ) == (len(first_sentence) + 1, len(response_text))


def test_indexes_are_sequential_for_different_decomposition_counts():
    response_text = (
        "The company launched its product, and the board approved the acquisition. "
        "The agency funded the project. "
        "The committee completed the review, and the company launched a product."
    )

    result = ClaimExtractionService().extract(response_text)

    assert result.total_claims == 5
    assert [claim.claim_index for claim in result.claims] == [0, 1, 2, 3, 4]
    assert [claim.text for claim in result.claims] == [
        "The company launched its product.",
        "the board approved the acquisition.",
        "The agency funded the project.",
        "The committee completed the review.",
        "the company launched a product.",
    ]


def test_conservative_decomposer_fallback_remains_one_claim():
    response_text = "The company launched its product and expanded operations."

    result = ClaimExtractionService().extract(response_text)

    assert result.total_claims == 1
    assert result.claims[0].text == response_text
    assert result.claims[0].claim_index == 0
    assert (result.claims[0].start_char, result.claims[0].end_char) == (
        0,
        len(response_text),
    )


def test_claims_retain_exact_sentence_offsets_with_whitespace_and_punctuation():
    response_text = (
        "  The company launched its product, and the board approved the acquisition!"
        "  The agency funded the project.  "
    )
    first_start = response_text.index("The company")
    first_end = response_text.index("!") + 1
    second_start = response_text.index("The agency")
    second_end = response_text.index(".", second_start) + 1

    result = ClaimExtractionService().extract(response_text)

    expected_source_spans = [
        (first_start, first_end, response_text[first_start:first_end]),
        (second_start, second_end, response_text[second_start:second_end]),
    ]
    assert result.total_claims == 3
    assert [
        (claim.start_char, claim.end_char)
        for claim in result.claims
    ] == [
        (first_start, first_end),
        (first_start, first_end),
        (second_start, second_end),
    ]
    for claim, (start_char, end_char, source_sentence) in zip(
        result.claims,
        [
            expected_source_spans[0],
            expected_source_spans[0],
            expected_source_spans[1],
        ],
    ):
        assert (claim.start_char, claim.end_char) == (start_char, end_char)
        assert response_text[claim.start_char:claim.end_char] == source_sentence


def test_decomposer_empty_result_does_not_invent_claims(monkeypatch):
    monkeypatch.setattr(
        "app.services.claim_extraction.decompose_sentence",
        lambda _sentence: [],
    )

    result = ClaimExtractionService().extract("A nonempty sentence.")

    assert result.total_claims == 0
    assert result.claims == []
