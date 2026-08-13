"""Framework-independent HTTP request and response records."""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import parse_qsl


@dataclass(frozen=True, slots=True)
class HttpRequest:
    method: str
    path: str
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    query: tuple[tuple[str, str], ...] = field(init=False, default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.upper().strip())
        path, _, raw_query = self.path.partition("?")
        object.__setattr__(self, "path", path)
        object.__setattr__(
            self,
            "query",
            tuple(parse_qsl(raw_query, keep_blank_values=True, max_num_fields=16)),
        )
        object.__setattr__(self, "headers", tuple(self.headers))


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    body: object

    def __post_init__(self) -> None:
        if not 100 <= self.status <= 599:
            raise ValueError("HTTP status must be within [100, 599]")
