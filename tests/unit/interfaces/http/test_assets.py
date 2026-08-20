import re

import pytest

from search_agent.interfaces.http import StaticAsset, StaticAssetStore


def test_loads_packaged_console_assets_with_exact_routes() -> None:
    assets = StaticAssetStore()

    index = assets.get("/")
    script = assets.get("/assets/app.js?version=1")
    styles = assets.get("/assets/shell.css")
    query = assets.get("/assets/query.js")
    source_files = assets.get("/assets/source-files.js")

    assert index is not None and b"Search Agent V4" in index.content
    assert b".docx" in index.content and b".xlsx" in index.content and b".pdf" in index.content
    assert index.content_type == "text/html; charset=utf-8"
    assert script is not None and b"bindCorpus" in script.content
    assert script.content_type == "text/javascript; charset=utf-8"
    assert styles is not None and b".app-shell" in styles.content
    assert query is not None and b"bindQuery" in query.content
    assert source_files is not None and b"sourceFromFile" in source_files.content
    assert b"corpus-library" in index.content
    assert b"corpusOverview" in assets.get("/assets/api.js").content
    assert b"renderCorpusOverview" in assets.get("/assets/corpus-list.js").content
    assert assets.get("/assets/app.css") is None
    assert assets.get("/assets/missing.js") is None


def test_can_inject_assets_and_rejects_empty_content() -> None:
    asset = StaticAsset(b"ok", "text/plain")
    assets = StaticAssetStore({"/custom": asset})

    assert assets.get("/custom") is asset
    with pytest.raises(ValueError, match="content must not be empty"):
        StaticAsset(b"", "text/plain")
    with pytest.raises(ValueError, match="type must not be blank"):
        StaticAsset(b"ok", " ")


def test_packaged_console_references_only_registered_assets() -> None:
    assets = StaticAssetStore()
    index = assets.get("/")
    assert index is not None

    pending = re.findall(rb'(?:href|src)="(/assets/[^"]+)"', index.content)
    visited: set[str] = set()
    while pending:
        route = pending.pop().decode()
        if route in visited:
            continue
        visited.add(route)
        asset = assets.get(route)
        assert asset is not None, route
        if route.endswith(".js"):
            pending.extend(re.findall(rb'from "(/assets/[^"]+)"', asset.content))

    assert "/assets/app.js" in visited
    assert "/assets/source-files.js" in visited
    assert "/assets/responsive.css" in visited
