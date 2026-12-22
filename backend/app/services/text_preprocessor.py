"""Utilities for splitting AI-generated responses into sentences."""

from dataclasses import dataclass

from app.services.sentence_boundaries import find_sentence_boundaries


@dataclass(frozen=True)
class Sentence:
    """A sentence and its position in the original response."""

    text: str
    sentence_index: int
    start_char: int
    end_char: int




def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences while preserving original character offsets."""

    if not text or not text.strip():
        return []

    sentences: list[Sentence] = []
    start = 0

    for boundary_end, next_start in find_sentence_boundaries(text):
        end = boundary_end

        while start < end and text[start].isspace():
            start += 1

        while end > start and text[end - 1].isspace():
            end -= 1

        if start < end:
            sentences.append(
                Sentence(
                    text=text[start:end],
                    sentence_index=len(sentences),
                    start_char=start,
                    end_char=end,
                )
            )

        start = next_start

    end = len(text)

    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    if start < end:
        sentences.append(
            Sentence(
                text=text[start:end],
                sentence_index=len(sentences),
                start_char=start,
                end_char=end,
            )
        )

    return sentences
