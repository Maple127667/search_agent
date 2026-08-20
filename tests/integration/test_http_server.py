import json
from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from search_agent.bootstrap import (
    AppSettings,
    FeatureSettings,
    ModelSettings,
    ServerSettings,
    StorageSettings,
    build_container,
)
from search_agent.interfaces.http import ApiController, HttpControllerPolicy
from search_agent.interfaces.http.server import handler_class
from search_agent.interfaces.workers import Worker


def test_live_http_adapter_serves_json_and_enforces_body_limit(tmp_path) -> None:
    settings = AppSettings(
        StorageSettings(str(tmp_path / "http.sqlite")),
        ModelSettings("https://models.example/v1", "secret"),
        FeatureSettings(semantic=False, graph=False, rerank=False),
        server=ServerSettings(api_token="test-token", max_body_bytes=8),
    )
    with build_container(settings) as container:
        controller = ApiController(
            container.querying,
            container.corpus,
            container.memory,
            Worker(container.jobs, container.maintenance),
            HttpControllerPolicy(
                api_token=settings.server.api_token,
                build_vector_by_default=settings.features.semantic,
            ),
        )
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0),
            handler_class(controller, settings.server.max_body_bytes),
        )
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address
        base_url = f"http://{host}:{port}"
        try:
            with urlopen(f"{base_url}/", timeout=2) as response:
                page = response.read()
                assert response.status == 200
                assert response.headers["Content-Type"] == "text/html; charset=utf-8"
                assert "default-src 'self'" in response.headers["Content-Security-Policy"]
                assert b"Search Agent V4" in page

            with urlopen(f"{base_url}/assets/app.js", timeout=2) as response:
                assert response.status == 200
                assert response.headers["X-Content-Type-Options"] == "nosniff"
                assert b"bindCorpus" in response.read()

            with urlopen(f"{base_url}/assets/source-files.js", timeout=2) as response:
                assert response.status == 200
                assert b"sourceFromFile" in response.read()

            health = Request(
                f"{base_url}/health",
                headers={"Authorization": "Bearer test-token"},
            )
            with urlopen(health, timeout=2) as response:
                assert response.status == 200
                assert json.loads(response.read()) == {"status": "ok"}

            oversized = Request(
                f"{base_url}/v1/memories",
                data=b'{"content":"too large"}',
                headers={
                    "Authorization": "Bearer test-token",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with pytest.raises(HTTPError) as raised:
                urlopen(oversized, timeout=2)
            assert raised.value.code == 413
            assert json.loads(raised.value.read()) == {"error": "request body too large"}
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
