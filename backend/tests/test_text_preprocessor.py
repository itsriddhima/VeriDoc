from app.services.text_preprocessor import split_sentences


def test_splits_multiple_sentences():
    text = "India is a country. Delhi is its capital. It has 28 states."

    result = split_sentences(text)

    assert [s.text for s in result] == [
        "India is a country.",
        "Delhi is its capital.",
        "It has 28 states.",
    ]


def test_preserves_original_offsets():
    text = "Hello world.  India is independent."

    result = split_sentences(text)

    for sentence in result:
        assert text[sentence.start_char:sentence.end_char] == sentence.text

    assert result[0].start_char == 0
    assert result[1].start_char == 14


def test_keeps_compound_sentence_intact():
    text = "India became independent in 1947 and adopted its constitution in 1950."

    result = split_sentences(text)

    assert len(result) == 1
    assert result[0].text == text


def test_handles_empty_input():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


def test_handles_decimal_numbers():
    text = "The value is 3.14. The result is final."

    result = split_sentences(text)

    assert [s.text for s in result] == [
        "The value is 3.14.",
        "The result is final.",
    ]


def test_sentence_indexes_are_sequential():
    result = split_sentences("First. Second. Third.")

    assert [s.sentence_index for s in result] == [0, 1, 2]
