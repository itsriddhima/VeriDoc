
"""Extract readable text and page titles from HTML using the standard library."""

from dataclasses import dataclass
from html.parser import HTMLParser
import re


_IGNORED_TAGS = frozenset(
    {
        "script",
        "style",
        "noscript",
        "nav",
        "footer",
        "header",
        "form",
        "aside",
        "svg",
        "iframe",
        "template",
    }
)

_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "li",
        "main",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)

_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCTUATION_RE = re.compile(r"\s+([,.;:!?%)\]}])")
_SPACE_AFTER_OPENING_PUNCTUATION_RE = re.compile(r"([(\[{])\s+")


class HTMLExtractionError(Exception):
    """Raised when readable text cannot be extracted from HTML."""


@dataclass(frozen=True)
class ExtractedHTMLResult:
    """Result containing the extracted page title and readable text."""

    title: str | None
    text: str


class _ReadableHTMLParser(HTMLParser):
    """Extract title and readable text while ignoring non-content elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)

        self._ignored_stack: list[str] = []
        self._in_title = False

        self._title_parts: list[str] = []
        self._body_parts: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        tag = tag.lower()

        if tag in _IGNORED_TAGS:
            self._ignored_stack.append(tag)
            return

        if self._ignored_stack:
            return

        if tag == "title":
            self._in_title = True
        elif tag in _BLOCK_TAGS:
            self._body_parts.append("\n")

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        # Handle self-closing tags without leaving parser state open.
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()

        if tag in self._ignored_stack:
            # Remove the matching ignored element and any malformed
            # nested ignored elements opened after it.
            index = len(self._ignored_stack) - 1 - self._ignored_stack[::-1].index(tag)
            del self._ignored_stack[index:]
            return

        if self._ignored_stack:
            return

        if tag == "title":
            self._in_title = False
        elif tag in _BLOCK_TAGS:
            self._body_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignored_stack or not data.strip():
            return

        if self._in_title:
            self._title_parts.append(data)
        else:
            # Separate adjacent text nodes so inline elements do not
            # accidentally merge words.
            if self._body_parts and not self._body_parts[-1].endswith(
                ("\n", " ")
            ):
                self._body_parts.append(" ")

            self._body_parts.append(data)

    def get_title(self) -> str | None:
        title = _SPACE_RE.sub(
            " ",
            "".join(self._title_parts),
        ).strip()

        return title or None

    def get_text(self) -> str:
        raw = "".join(self._body_parts)

        lines = [
            _SPACE_RE.sub(" ", line).strip()
            for line in raw.splitlines()
        ]

        # Remove empty lines and retain paragraph boundaries.
        paragraphs = [
            line for line in lines if line
        ]

        text = "\n".join(paragraphs)

        # Normalize spacing around punctuation.
        text = _SPACE_BEFORE_PUNCTUATION_RE.sub(r"\1", text)
        text = _SPACE_AFTER_OPENING_PUNCTUATION_RE.sub(r"\1", text)

        return text.strip()


class HTMLExtractor:
    """Extract a page title and readable body text from HTML."""

    def extract(self, html: str) -> ExtractedHTMLResult:
        """Parse HTML and return normalized title and body text."""

        if not isinstance(html, str) or not html.strip():
            raise HTMLExtractionError("HTML content is empty.")

        parser = _ReadableHTMLParser()

        try:
            parser.feed(html)
            parser.close()
        except (ValueError, AssertionError) as exc:
            raise HTMLExtractionError(
                "HTML content could not be parsed."
            ) from exc

        text = parser.get_text()

        if not text:
            raise HTMLExtractionError(
                "No readable text could be extracted from the HTML."
            )

        return ExtractedHTMLResult(
            title=parser.get_title(),
            text=text,
        )
