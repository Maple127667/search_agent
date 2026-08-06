import asyncio
import json
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from search_agent.adapters.models import ModelProtocolError, ModelTransportError
from search_agent.adapters.models.transport import TransportConfig, UrllibJsonTransport


def test_posts_json_with_auth_and_retries_transient_status() -> None:
    requests: list[Request] = []
    sleeps: list[float] = []

    def sender(request: Request, timeout: float) -> bytes:
        requests.append(request)
        assert timeout == 2.0
        if len(requests) == 1:
            raise HTTPError(
                request.full_url,
                429,
                "rate limited",
                {},
                BytesIO(b'{"error":{"message":"slow down"}}'),
            )
        return b'{"ok":true}'

    async def sleeper(delay: float) -> None:
        sleeps.append(delay)

    transport = UrllibJsonTransport(
        TransportConfig("https://models.example/v1/", "secret", 2.0, 2, 0.1),
        sender=sender,
        sleeper=sleeper,
    )

    result = asyncio.run(transport.post("/chat/completions", {"model": "fast"}))

    assert result == {"ok": True}
    assert sleeps == [0.1]
    assert requests[-1].full_url == "https://models.example/v1/chat/completions"
    assert requests[-1].get_header("Authorization") == "Bearer secret"
    assert json.loads(requests[-1].data or b"") == {"model": "fast"}


def test_does_not_retry_auth_error_and_extracts_safe_message() -> None:
    calls = 0

    def sender(request: Request, timeout: float) -> bytes:
        nonlocal calls
        calls += 1
        raise HTTPError(
            request.full_url,
            401,
            "unauthorized",
            {},
            BytesIO(b'{"error":{"message":"invalid key"}}'),
        )

    transport = UrllibJsonTransport(
        TransportConfig("https://models.example/v1", "secret"), sender=sender
    )

    with pytest.raises(ModelTransportError, match="invalid key") as raised:
        asyncio.run(transport.post("chat/completions", {}))
    assert raised.value.status_code == 401
    assert calls == 1


@pytest.mark.parametrize("response", [b"[]", b"not-json"])
def test_rejects_invalid_success_payload(response: bytes) -> None:
    transport = UrllibJsonTransport(
        TransportConfig("https://models.example/v1", "secret"),
        sender=lambda request, timeout: response,
    )

    with pytest.raises(ModelProtocolError):
        asyncio.run(transport.post("chat/completions", {}))


@pytest.mark.parametrize(
    ("field", "value"),
    [("base_url", ""), ("api_key", ""), ("timeout_seconds", 0), ("max_attempts", 0)],
)
def test_transport_config_validation(field: str, value: object) -> None:
    values: dict[str, object] = {
        "base_url": "https://models.example/v1",
        "api_key": "secret",
        "timeout_seconds": 1.0,
        "max_attempts": 1,
    }
    values[field] = value
    with pytest.raises(ValueError):
        TransportConfig(
            base_url=str(values["base_url"]),
            api_key=str(values["api_key"]),
            timeout_seconds=float(values["timeout_seconds"]),
            max_attempts=int(values["max_attempts"]),
        )


def test_transport_config_repr_redacts_api_key() -> None:
    config = TransportConfig("https://models.example/v1", "never-log-this")

    assert "never-log-this" not in repr(config)
