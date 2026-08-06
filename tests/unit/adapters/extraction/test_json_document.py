import asyncio

import pytest

from search_agent.adapters.extraction import JsonExtractor

from .conftest import make_source


def test_flattens_json_leaves_with_rfc6901_paths() -> None:
    extractor = JsonExtractor()
    source = make_source(uri="file:///examples/settings.json", media_type="application/json")

    document = asyncio.run(
        extractor.extract(
            source, b'{"service":{"region":"east"},"a/b":{"~key":true}}'
        )
    )

    assert [block.text for block in document.blocks] == [
        'service.region: "east"',
        "a/b.~key: true",
    ]
    assert document.blocks[0].section_path == ("service", "region")
    assert document.blocks[1].metadata == (("json_pointer", "/a~1b/~0key"),)


def test_handles_empty_container_and_reports_invalid_json() -> None:
    extractor = JsonExtractor()
    source = make_source(uri="file:///examples/empty.json", media_type="application/json")

    document = asyncio.run(extractor.extract(source, b"{}"))
    assert document.blocks[0].text == "{}"
    with pytest.raises(ValueError, match="line 1, column 2"):
        asyncio.run(extractor.extract(source, b"{"))
