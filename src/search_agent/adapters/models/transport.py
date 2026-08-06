"""Dependency-free JSON HTTP transport with bounded transient retries."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .errors import ModelProtocolError, ModelTransportError

JsonObject = dict[str, object]
_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})


class JsonTransport(Protocol):
    async def post(self, path: str, payload: Mapping[str, object]) -> JsonObject: ...


@dataclass(frozen=True, slots=True)
class TransportConfig:
    base_url: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 30.0
    max_attempts: int = 3
    initial_backoff_seconds: float = 0.25
    headers: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("base_url", "api_key"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must not be blank")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.initial_backoff_seconds < 0:
            raise ValueError("initial_backoff_seconds must be non-negative")


Sender = Callable[[Request, float], bytes]
Sleeper = Callable[[float], Awaitable[None]]


class UrllibJsonTransport:
    def __init__(
        self,
        config: TransportConfig,
        *,
        sender: Sender | None = None,
        sleeper: Sleeper = asyncio.sleep,
    ) -> None:
        self._config = config
        self._sender = sender or self._send
        self._sleeper = sleeper

    async def post(self, path: str, payload: Mapping[str, object]) -> JsonObject:
        request = Request(
            f"{self._config.base_url.rstrip('/')}/{path.lstrip('/')}",
            data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(),
            headers={
                "Authorization": f"Bearer {self._config.api_key}",
                "Content-Type": "application/json",
                **dict(self._config.headers),
            },
            method="POST",
        )
        for attempt in range(1, self._config.max_attempts + 1):
            try:
                raw = await asyncio.to_thread(
                    self._sender, request, self._config.timeout_seconds
                )
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise ModelProtocolError("model endpoint returned a non-object JSON payload")
                return cast(JsonObject, value)
            except json.JSONDecodeError as error:
                raise ModelProtocolError("model endpoint returned invalid JSON") from error
            except HTTPError as error:
                message = self._http_error_message(error)
                retryable = error.code in _RETRYABLE_STATUS
                failure = ModelTransportError(message, status_code=error.code)
            except (TimeoutError, URLError, OSError) as error:
                retryable = True
                failure = ModelTransportError(f"model endpoint unavailable: {error}")
            if not retryable or attempt == self._config.max_attempts:
                raise failure
            await self._sleeper(self._config.initial_backoff_seconds * (2 ** (attempt - 1)))
        raise AssertionError("retry loop exhausted without returning or raising")

    @staticmethod
    def _send(request: Request, timeout: float) -> bytes:
        with urlopen(request, timeout=timeout) as response:
            return cast(bytes, response.read())

    @staticmethod
    def _http_error_message(error: HTTPError) -> str:
        try:
            payload = json.loads(error.read())
            detail = payload.get("error", payload) if isinstance(payload, dict) else payload
            if isinstance(detail, dict):
                value = detail.get("message")
                if isinstance(value, str) and value.strip():
                    return f"model endpoint HTTP {error.code}: {value.strip()}"
        except (json.JSONDecodeError, OSError):
            pass
        return f"model endpoint HTTP {error.code}"
