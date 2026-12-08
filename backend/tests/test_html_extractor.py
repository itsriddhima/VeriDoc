"""Unit tests for HTML-to-text extraction."""

import pytest

from app.services.html_extractor import HTMLExtractionError, HTMLExtractor


def test_extracts_title_and_readable_text_stripping_non_content():
    """Title and body text are extracted while scripts, styles, nav, header, footer, and forms are removed."""
    html = """
    <html>
      <head>
        <title>  Research   Article  </title>
        <style>body { color: red; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <header>Site Header</header>
        <nav><a href="/">Home</a> | <a href="/about">About</a></nav>
        <main>
          <h1>Main   Heading</h1>
          <p>First paragraph   with   extra spaces.</p>
          <p>Second paragraph.</p>
        </main>
        <form><input type="text" value="Search" /></form>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    extractor = HTMLExtractor()
    result = extractor.extract(html)

    assert result.title == "Research Article"
    assert "Main Heading" in result.text
    assert "First paragraph with extra spaces." in result.text
    assert "Second paragraph." in result.text
    for noise in ("ignore me", "color: red", "Site Header", "Home", "Copyright 2026"):
        assert noise not in result.text


@pytest.mark.parametrize(
    "bad_html",
    [
        "",
        "   ",
        "<html><head><title>Only Title</title></head><body><script>var x=1;</script></body></html>",
        "<html><body><nav>Menu</nav><footer>Footer</footer></body></html>",
    ],
)
def test_rejects_empty_or_unusable_html(bad_html: str):
    """Pages with no meaningful extracted text raise HTMLExtractionError."""
    extractor = HTMLExtractor()
    with pytest.raises(HTMLExtractionError):
        extractor.extract(bad_html)
