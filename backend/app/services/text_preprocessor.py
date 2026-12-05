"""Utilities for splitting AI-generated responses into sentences."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Sentence:
    """A sentence and its position in the original response."""

    text: str
    sentence_index: int
    start_char: int
    end_char: int


_SENTENCE_BOUNDARY = re.compile(
    r'(?<=[.!?])(?:["\')\]]*)\s+'
)


def split_sentences(text: str) -> list[Sentence]:
    """Split text into sentences while preserving original character offsets."""

    if not text or not text.strip():
        return []

    sentences: list[Sentence] = []
    start = 0

    for match in _SENTENCE_BOUNDARY.finditer(text):
        end = match.start()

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

        start = match.end()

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
