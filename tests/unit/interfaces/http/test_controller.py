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
from search_agent.interfaces.http import ApiController, HttpControllerPolicy, HttpRequest
from search_agent.interfaces.workers import Worker
from search_agent.ports import ModelTransportError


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


def build_controller(container, app_settings: AppSettings, *, querying=None) -> ApiController:
    return ApiController(
        querying or container.querying,
        container.corpus,
        container.memory,
        Worker(container.jobs, container.maintenance),
        HttpControllerPolicy(
            api_token=app_settings.server.api_token,
            build_vector_by_default=app_settings.features.semantic,
        ),
    )


def test_http_policy_repr_hides_bearer_token() -> None:
    assert "model-secret" not in repr(HttpControllerPolicy(api_token="model-secret"))


def test_auth_health_corpus_and_memory_endpoints(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings)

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
        controller = build_controller(container, app_settings)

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


def test_maps_stable_model_transport_error_without_adapter_dependency(tmp_path: Path) -> None:
    class UnavailableQuery:
        async def ask(self, command):
            raise ModelTransportError("model endpoint HTTP 502", status_code=502)

    app_settings = settings(tmp_path, token="")
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings, querying=UnavailableQuery())
        response = asyncio.run(
            controller.handle(request("/v1/query", {"question": "anything"}, token=""))
        )

    assert response.status == 502
    assert response.body == {"error": "model endpoint HTTP 502"}


def test_corpus_overview_returns_aggregated_sources(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings)

        # Seed two sources via the corpus endpoint
        asyncio.run(
            controller.handle(
                request(
                    "/v1/corpus/sources",
                    {
                        "sources": [
                            {
                                "uri": "memory://examples/handbook.md",
                                "display_name": "Handbook",
                                "media_type": "text/markdown",
                                "content_base64": base64.b64encode(
                                    b"# Handbook\n\nKeep two verified backups."
                                ).decode(),
                            },
                            {
                                "uri": "memory://examples/runbook.md",
                                "display_name": "Runbook",
                                "media_type": "text/markdown",
                                "content_base64": base64.b64encode(
                                    b"# Runbook\n\nTest restoration every month."
                                ).decode(),
                            },
                        ]
                    },
                )
            )
        )

        overview = asyncio.run(controller.handle(request("/v1/corpus/overview", method="GET")))

    assert overview.status == 200
    body = overview.body
    assert isinstance(body, dict)
    assert body["total_sources"] == 2
    assert body["total_nodes"] >= 4
    assert body["active_snapshot_id"] is not None
    names = [s["display_name"] for s in body["sources"]]
    assert names == ["Handbook", "Runbook"]
    assert all(s["is_published"] for s in body["sources"])


def test_corpus_overview_preserves_same_display_name_and_supports_pagination(
    tmp_path: Path,
) -> None:
    """Distinct source URIs remain visible even when display names collide."""
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings)
        asyncio.run(
            controller.handle(
                request(
                    "/v1/corpus/sources",
                    {
                        "sources": [
                            {
                                "uri": "browser-upload:///guide.md",
                                "display_name": "Guide",
                                "media_type": "text/markdown",
                                "content_base64": base64.b64encode(b"# Guide\n\nContent.").decode(),
                            },
                            {
                                "uri": "file:///local/guide.md",
                                "display_name": "Guide",
                                "media_type": "text/markdown",
                                "content_base64": base64.b64encode(b"# Guide\n\nContent.").decode(),
                            },
                        ]
                    },
                )
            )
        )

        overview = asyncio.run(
            controller.handle(request("/v1/corpus/overview?offset=0&limit=1", method="GET"))
        )
        next_page = asyncio.run(
            controller.handle(request("/v1/corpus/overview?offset=1&limit=1", method="GET"))
        )

    body = overview.body
    assert body["total_sources"] == 2
    assert body["returned_sources"] == 1
    assert body["next_offset"] == 1
    names = [s["display_name"] for s in body["sources"]]
    assert names == ["Guide"]
    assert next_page.body["returned_sources"] == 1
    assert next_page.body["next_offset"] is None


def test_corpus_overview_rejects_invalid_pagination(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings)
        non_integer = asyncio.run(
            controller.handle(request("/v1/corpus/overview?limit=many", method="GET"))
        )
        too_large = asyncio.run(
            controller.handle(request("/v1/corpus/overview?limit=501", method="GET"))
        )
        repeated = asyncio.run(
            controller.handle(request("/v1/corpus/overview?limit=1&limit=2", method="GET"))
        )

    assert non_integer.status == 422
    assert too_large.status == 422
    assert repeated.status == 422


def test_corpus_overview_is_unauthorized_without_token(tmp_path: Path) -> None:
    app_settings = settings(tmp_path)
    with build_container(app_settings) as container:
        controller = build_controller(container, app_settings)
        response = asyncio.run(
            controller.handle(request("/v1/corpus/overview", method="GET", token=""))
        )
    assert response.status == 401
