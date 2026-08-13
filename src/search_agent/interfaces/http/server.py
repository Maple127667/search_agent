"""Thin ThreadingHTTPServer adapter around the framework-independent controller."""

from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from search_agent.bootstrap import ApplicationContainer, AppSettings

from .assets import StaticAsset, StaticAssetStore
from .controller import ApiController
from .types import HttpRequest, HttpResponse


def handler_class(
    controller: ApiController,
    max_body_bytes: int,
    assets: StaticAssetStore | None = None,
) -> type[BaseHTTPRequestHandler]:
    if max_body_bytes < 1:
        raise ValueError("max_body_bytes must be positive")

    static = assets or StaticAssetStore()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            asset = static.get(self.path)
            if asset is not None:
                self._write_asset(asset)
                return
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def _handle(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._write(HttpResponse(400, {"error": "invalid Content-Length"}))
                return
            if length < 0 or length > max_body_bytes:
                self._write(HttpResponse(413, {"error": "request body too large"}))
                return
            body = self.rfile.read(length) if length else b""
            try:
                request = HttpRequest(
                    self.command,
                    self.path,
                    body,
                    tuple((key, value) for key, value in self.headers.items()),
                )
            except ValueError:
                self._write(HttpResponse(400, {"error": "invalid request target"}))
                return
            response = asyncio.run(controller.handle(request))
            self._write(response)

        def _write(self, response: HttpResponse) -> None:
            data = json.dumps(
                response.body, ensure_ascii=False, separators=(",", ":")
            ).encode()
            self.send_response(response.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._security_headers()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _write_asset(self, asset: StaticAsset) -> None:
            self.send_response(200)
            self.send_header("Content-Type", asset.content_type)
            self.send_header("Cache-Control", "no-store")
            self._security_headers()
            self.send_header("Content-Length", str(len(asset.content)))
            self.end_headers()
            self.wfile.write(asset.content)

        def _security_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
                "frame-ancestors 'none'; form-action 'self'",
            )

        def log_message(self, format: str, *args: object) -> None:
            return

    return Handler


def serve(container: ApplicationContainer, settings: AppSettings) -> None:
    controller = ApiController(container, settings)
    handler = handler_class(controller, settings.server.max_body_bytes)
    server = ThreadingHTTPServer((settings.server.host, settings.server.port), handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
