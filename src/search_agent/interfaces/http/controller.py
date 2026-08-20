"""Map versioned JSON endpoints to application use cases."""

from __future__ import annotations

import base64
import binascii
import hmac
import json
from collections.abc import Mapping
from uuid import uuid4

from search_agent.application.corpus import BrowseCorpus, UpdateCorpus
from search_agent.application.ingestion import IngestSource
from search_agent.application.memory import Remember
from search_agent.application.querying import AskQuery
from search_agent.application.retrieval import NoActiveSnapshotError
from search_agent.domain import (
    MemoryKind,
    MemoryProvenance,
    Query,
    QueryIntent,
    SourceKind,
)
from search_agent.interfaces.serialization import to_primitive
from search_agent.ports import ModelTransportError

from .dependencies import (
    CorpusUseCase,
    HttpControllerPolicy,
    MemoryUseCase,
    QueryUseCase,
    WorkerUseCase,
)
from .types import HttpRequest, HttpResponse


class ApiController:
    def __init__(
        self,
        querying: QueryUseCase,
        corpus: CorpusUseCase,
        memory: MemoryUseCase,
        worker: WorkerUseCase,
        policy: HttpControllerPolicy | None = None,
    ) -> None:
        self._querying = querying
        self._corpus_use_case = corpus
        self._memory = memory
        self._worker = worker
        self._policy = policy or HttpControllerPolicy()

    async def handle(self, request: HttpRequest) -> HttpResponse:
        if not self._authorized(request):
            return HttpResponse(401, {"error": "unauthorized"})
        if request.method == "GET" and request.path == "/health":
            return HttpResponse(200, {"status": "ok"})
        if request.method == "GET" and request.path == "/v1/corpus/overview":
            try:
                overview = await self._corpus_use_case.overview(
                    BrowseCorpus(
                        offset=_query_integer(request, "offset", 0),
                        limit=_query_integer(request, "limit", 100),
                    )
                )
                return HttpResponse(200, to_primitive(overview))
            except (ValueError, TypeError) as error:
                return HttpResponse(422, {"error": str(error)})
            except RuntimeError:
                return HttpResponse(500, {"error": "internal service error"})
        if request.method != "POST":
            return HttpResponse(404, {"error": "route not found"})
        try:
            payload = self._payload(request.body)
            if request.path == "/v1/query":
                result = await self._query(payload)
            elif request.path == "/v1/corpus/sources":
                result = await self._corpus(payload)
            elif request.path == "/v1/memories":
                result = await self._remember(payload)
            elif request.path == "/v1/memory/sweep":
                result = await self._memory.sweep()
            elif request.path == "/v1/worker/run-once":
                result = await self._worker.run_once()
            else:
                return HttpResponse(404, {"error": "route not found"})
            return HttpResponse(200, to_primitive(result))
        except json.JSONDecodeError:
            return HttpResponse(400, {"error": "request body must be valid JSON"})
        except (ValueError, KeyError, TypeError, binascii.Error) as error:
            return HttpResponse(422, {"error": str(error)})
        except NoActiveSnapshotError as error:
            return HttpResponse(409, {"error": str(error)})
        except ModelTransportError as error:
            return HttpResponse(502, {"error": str(error)})
        except RuntimeError:
            return HttpResponse(500, {"error": "internal service error"})

    def _authorized(self, request: HttpRequest) -> bool:
        expected = self._policy.api_token
        if not expected:
            return True
        headers = {key.casefold(): value for key, value in request.headers}
        supplied = headers.get("authorization", "")
        prefix = "Bearer "
        return supplied.startswith(prefix) and hmac.compare_digest(
            supplied[len(prefix) :], expected
        )

    @staticmethod
    def _payload(body: bytes) -> dict[str, object]:
        value = json.loads(body or b"{}")
        if not isinstance(value, dict):
            raise TypeError("request body must be a JSON object")
        return value

    async def _query(self, payload: Mapping[str, object]) -> object:
        question = _required_string(payload, "question")
        history = _string_list(payload.get("history", []), "history")
        intent = QueryIntent(_optional_string(payload, "intent", QueryIntent.LOOKUP.value))
        evidence_limit = payload.get("evidence_limit")
        if evidence_limit is not None and (
            not isinstance(evidence_limit, int) or isinstance(evidence_limit, bool)
        ):
            raise TypeError("evidence_limit must be an integer")
        query = Query(
            f"query-{uuid4().hex}", question, intent, conversation_turns=history
        )
        return await self._querying.ask(AskQuery(query, evidence_limit=evidence_limit))

    async def _corpus(self, payload: Mapping[str, object]) -> object:
        raw_sources = payload.get("sources")
        if not isinstance(raw_sources, list):
            raise TypeError("sources must be an array")
        sources = tuple(self._source(item) for item in raw_sources)
        return await self._corpus_use_case.update(
            UpdateCorpus(
                sources,
                build_vector=_optional_bool(
                    payload, "build_vector", self._policy.build_vector_by_default
                ),
                activate=_optional_bool(payload, "activate", True),
                enqueue_graph=_optional_bool(payload, "enqueue_graph", True),
            )
        )

    async def _remember(self, payload: Mapping[str, object]) -> object:
        return await self._memory.remember(
            Remember(
                _required_string(payload, "content"),
                MemoryKind(_optional_string(payload, "kind", MemoryKind.EPISODIC.value)),
                MemoryProvenance(
                    _optional_string(
                        payload, "provenance", MemoryProvenance.USER_ASSERTED.value
                    )
                ),
                _optional_float(payload, "salience", 0.7),
                _optional_float(payload, "confidence", 0.8),
                _optional_float(payload, "priority_weight", 1.0),
                pinned=_optional_bool(payload, "pinned", False),
            )
        )

    @staticmethod
    def _source(value: object) -> IngestSource:
        if not isinstance(value, dict):
            raise TypeError("each source must be an object")
        if "content_base64" in value:
            encoded = _required_string(value, "content_base64")
            content = base64.b64decode(encoded, validate=True)
        else:
            content = _required_string(value, "content").encode()
        metadata = value.get("metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("source metadata must be an object")
        return IngestSource(
            _required_string(value, "uri"),
            _required_string(value, "display_name"),
            _required_string(value, "media_type"),
            SourceKind(_optional_string(value, "kind", SourceKind.URI.value)),
            content,
            metadata=tuple((str(key), str(item)) for key, item in metadata.items()),
        )


def _required_string(value: Mapping[str, object], key: str) -> str:
    item = value[key]
    if not isinstance(item, str) or not item.strip():
        raise TypeError(f"{key} must be a non-blank string")
    return item.strip()


def _optional_string(value: Mapping[str, object], key: str, default: str) -> str:
    return default if key not in value else _required_string(value, key)


def _optional_bool(value: Mapping[str, object], key: str, default: bool) -> bool:
    item = value.get(key, default)
    if not isinstance(item, bool):
        raise TypeError(f"{key} must be a boolean")
    return item


def _optional_float(value: Mapping[str, object], key: str, default: float) -> float:
    item = value.get(key, default)
    if not isinstance(item, (int, float)) or isinstance(item, bool):
        raise TypeError(f"{key} must be numeric")
    return float(item)


def _string_list(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"{key} must be an array of strings")
    return tuple(value)


def _query_integer(request: HttpRequest, key: str, default: int) -> int:
    values = [value for name, value in request.query if name == key]
    if not values:
        return default
    if len(values) > 1:
        raise TypeError(f"{key} must appear at most once")
    try:
        return int(values[0])
    except ValueError as error:
        raise TypeError(f"{key} must be an integer") from error
