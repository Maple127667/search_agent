"""Load a small, immutable set of packaged web-console assets."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class StaticAsset:
    content: bytes
    content_type: str

    def __post_init__(self) -> None:
        if not self.content:
            raise ValueError("static asset content must not be empty")
        if not self.content_type.strip():
            raise ValueError("static asset content type must not be blank")


class StaticAssetStore:
    _FILES: ClassVar[dict[str, tuple[str, str]]] = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/assets/app.css": ("app.css", "text/css; charset=utf-8"),
        "/assets/app.js": ("app.js", "text/javascript; charset=utf-8"),
        "/assets/api.js": ("api.js", "text/javascript; charset=utf-8"),
        "/assets/ui.js": ("ui.js", "text/javascript; charset=utf-8"),
    }

    def __init__(self, assets: dict[str, StaticAsset] | None = None) -> None:
        self._assets = dict(assets) if assets is not None else self._load_packaged()

    def get(self, path: str) -> StaticAsset | None:
        normalized = path.split("?", 1)[0]
        return self._assets.get(normalized)

    @classmethod
    def _load_packaged(cls) -> dict[str, StaticAsset]:
        package = files("search_agent.interfaces.http.static")
        return {
            route: StaticAsset(package.joinpath(filename).read_bytes(), content_type)
            for route, (filename, content_type) in cls._FILES.items()
        }
