import asyncio

from search_agent.adapters.extraction import PlainTextExtractor
from search_agent.ports import ExtractorPort

from .conftest import make_source


def test_supports_media_type_or_known_suffix() -> None:
    extractor = PlainTextExtractor()

    assert isinstance(extractor, ExtractorPort)
    assert extractor.supports("text/plain; charset=utf-8", "file:///a.bin")
    assert extractor.supports("application/octet-stream", "file:///a.CSV?revision=1")
    assert not extractor.supports("application/pdf", "file:///a.pdf")


def test_extracts_paragraphs_with_exact_offsets() -> None:
    extractor = PlainTextExtractor()
    content = "First line.\nStill first.\n\n第二段。\n".encode()

    document = asyncio.run(extractor.extract(make_source(), content))

    assert [block.text for block in document.blocks] == ["First line.\nStill first.", "第二段。"]
    assert [(block.line_start, block.line_end) for block in document.blocks] == [(1, 2), (4, 4)]
    for block in document.blocks:
        decoded = content.decode()
        assert decoded[block.char_start : block.char_end] == block.text
