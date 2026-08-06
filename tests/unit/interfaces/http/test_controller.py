import asyncio
import base64
import json
from pathlib import Path

from search_agent.bootstrap import (
    AppSettings,
    FeatureSettings,
    ModelSettings,
    ServerSettings,
    StorageSettings,
    build_container,
)
from search_agent.interfaces.http import ApiController, HttpRequest


def settings(tmp_path: Path, token: str = "secret") -> AppSettings:
    return AppSettings(
        StorageSettings(str(tmp_path / "knowledge.sqlite")),
        ModelSettings("https://models.example/v1", "model-secret"),
        FeatureSettings(semantic=False, graph=False, rerank=False),
        server=ServerSettings(api_token=token),
    )


def request(
    path: str,
    body: object = None,
    *,
    method: str = "POST",
    token: str = "secret",
) -> HttpRequest:
    headers = (("Authorization", f"Bearer {token}"),) if token else ()
    content = b"" if body is None else json.dumps(body).encode()
    return HttpRequest(method, path, content, headers)


def test_auth_health_corpus_and_memory_endpoints(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = ApiController(container, app_settings)

        unauthorized = asyncio.run(controller.handle(request("/health", method="GET", token="")))
        health = asyncio.run(controller.handle(request("/health", method="GET")))
        corpus = asyncio.run(
            controller.handle(
                request(
                    "/v1/corpus/sources",
                    {
                        "sources": [
                            {
                                "uri": "memory://examples/recovery.md",
                                "display_name": "Example recovery guide",
                                "media_type": "text/markdown",
                                "content_base64": base64.b64encode(
                                    b"# Recovery\n\nKeep two verified backups."
                                ).decode(),
                            }
                        ]
                    },
                )
            )
        )
        memory = asyncio.run(
            controller.handle(
                request(
                    "/v1/memories",
                    {"content": "Prefer concise answers", "pinned": True},
                )
            )
        )

    assert unauthorized.status == 401
    assert health.status == 200 and health.body == {"status": "ok"}
    assert corpus.status == 200
    assert isinstance(corpus.body, dict)
    assert corpus.body["index"]["node_count"] == 2
    assert memory.status == 200
    assert isinstance(memory.body, dict)
    assert memory.body["content"] == "Prefer concise answers"


def test_maps_invalid_requests_and_missing_snapshot(tmp_path: Path) -> None:
    app_settings = settings(tmp_path, token="")
    with build_container(app_settings) as container:
        controller = ApiController(container, app_settings)

        invalid_json = asyncio.run(
            controller.handle(HttpRequest("POST", "/v1/memories", b"{"))
        )
        invalid_shape = asyncio.run(
            controller.handle(request("/v1/corpus/sources", {"sources": "not-array"}, token=""))
        )
        boolean_limit = asyncio.run(
            controller.handle(
                request(
                    "/v1/query",
                    {"question": "anything", "evidence_limit": True},
                    token="",
                )
            )
        )
        no_snapshot = asyncio.run(
            controller.handle(request("/v1/query", {"question": "anything"}, token=""))
        )
        missing = asyncio.run(controller.handle(request("/missing", {}, token="")))
        wrong_method = asyncio.run(
            controller.handle(request("/v1/memories", method="GET", token=""))
        )

    assert invalid_json.status == 400
    assert invalid_shape.status == 422
    assert boolean_limit.status == 422
    assert no_snapshot.status == 409
    assert missing.status == 404
    assert wrong_method.status == 404
