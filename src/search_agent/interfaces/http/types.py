"""Framework-independent HTTP request and response records."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class HttpRequest:
    method: str
    path: str
    body: bytes = b""
    headers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", self.method.upper().strip())
        object.__setattr__(self, "path", self.path.split("?", 1)[0])
        object.__setattr__(self, "headers", tuple(self.headers))


@dataclass(frozen=True, slots=True)
class HttpResponse:
    status: int
    body: object

    def __post_init__(self) -> None:
        if not 100 <= self.status <= 599:
            raise ValueError("HTTP status must be within [100, 599]")

