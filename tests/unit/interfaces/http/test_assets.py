import pytest

from search_agent.interfaces.http import StaticAsset, StaticAssetStore


def test_loads_packaged_console_assets_with_exact_routes() -> None:
    assets = StaticAssetStore()

    index = assets.get("/")
    script = assets.get("/assets/app.js?version=1")
    styles = assets.get("/assets/app.css")

    assert index is not None and b"Search Agent V4" in index.content
    assert b".docx" in index.content and b".xlsx" in index.content and b".pdf" in index.content
    assert index.content_type == "text/html; charset=utf-8"
    assert script is not None and b"SearchAgentApi" in script.content
    assert script.content_type == "text/javascript; charset=utf-8"
    assert styles is not None and b".app-shell" in styles.content
    assert assets.get("/assets/missing.js") is None


def test_can_inject_assets_and_rejects_empty_content() -> None:
    asset = StaticAsset(b"ok", "text/plain")
    assets = StaticAssetStore({"/custom": asset})

    assert assets.get("/custom") is asset
    with pytest.raises(ValueError, match="content must not be empty"):
        StaticAsset(b"", "text/plain")
    with pytest.raises(ValueError, match="type must not be blank"):
        StaticAsset(b"ok", " ")
