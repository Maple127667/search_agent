import asyncio

from search_agent.adapters.extraction import MarkdownExtractor
from search_agent.domain import NodeKind

from .conftest import make_source


def test_extracts_markdown_structure_and_locations() -> None:
    text = """# Recovery Guide

Keep two verified backups.

- Test restoration monthly

| Copy | Region |
| --- | --- |
| A | East |

```python
verify("backup")
```
"""
    extractor = MarkdownExtractor()
    source = make_source(uri="file:///examples/recovery.md", media_type="text/markdown")

    document = asyncio.run(extractor.extract(source, text.encode()))

    assert document.title == "Recovery Guide"
    assert [block.kind for block in document.blocks] == [
        NodeKind.SECTION,
        NodeKind.PARAGRAPH,
        NodeKind.LIST_ITEM,
        NodeKind.TABLE,
        NodeKind.CODE,
    ]
    assert [block.ordinal for block in document.blocks] == list(range(5))
    assert all(block.section_path == ("Recovery Guide",) for block in document.blocks)
    assert document.blocks[-1].metadata == (("language", "python"),)
    for block in document.blocks:
        assert text[block.char_start : block.char_end] == block.text


def test_supports_markdown_suffix_and_skips_empty_fence() -> None:
    extractor = MarkdownExtractor()

    assert extractor.supports("application/octet-stream", "file:///note.MD?raw=1")
    document = asyncio.run(
        extractor.extract(
            make_source(uri="file:///note.md", media_type="text/markdown"), b"```\n```\n"
        )
    )
    assert document.blocks == ()
