"""Tests for document-level evidence reading."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest

from search_agent.application.evidence import (
    DocumentReadError,
    DocumentReadingPolicy,
    DocumentReadingService,
    EvidenceReadiness,
    ReadDocuments,
)
from search_agent.application.retrieval import FusedCandidate
from search_agent.domain import (
    ContentFingerprint,
    EvidenceView,
    KnowledgeNode,
    Locator,
    NodeKind,
    Query,
    RetrievalRoute,
    Snapshot,
    SnapshotState,
    SourceRevision,
)
from search_agent.ports import ModelRequest, ModelResponse


class StubCatalog:
    def __init__(
        self,
        snapshot: Snapshot | None,
        nodes_by_revision: dict[str, tuple] | None = None,
    ) -> None:
        self._snapshot = snapshot
        self._nodes = nodes_by_revision or {}

    async def snapshot_by_id(self, snapshot_id: str) -> Snapshot | None:
        return self._snapshot

    async def nodes_by_revision(self, revision_id: str) -> tuple:
        return self._nodes.get(revision_id, ())


class StubModel:
    model_id = "stub-documents"

    def __init__(
        self,
        response_text: str = "",
        *,
        error: Exception | None = None,
    ) -> None:
        self._response_text = response_text
        self._error = error
        self.requests: list[ModelRequest] = []

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self._error is not None:
            raise self._error
        return ModelResponse(self._response_text, self.model_id)


def revision(source_id: str) -> SourceRevision:
    return SourceRevision(
        f"revision-{source_id}",
        source_id,
        ContentFingerprint("sha256", source_id.encode().hex() * 4),
        datetime(2026, 1, 2, tzinfo=UTC),
        10,
        "test-extractor",
        datetime(2026, 1, 1, tzinfo=UTC),
    )


def node(node_id: str, text: str, ordinal: int, title: str | None = None) -> KnowledgeNode:
    return KnowledgeNode(
        node_id,
        NodeKind.SECTION,
        text,
        Locator("placeholder", "placeholder", "file:///placeholder"),
        ordinal,
        title=title,
    )


def candidate(node_id: str, text: str, score: float, source_id: str) -> FusedCandidate:
    return FusedCandidate(
        EvidenceView(
            node_id,
            text,
            Locator(source_id, f"revision-{source_id}", f"file:///docs/{source_id}.md"),
        ),
        score,
        (RetrievalRoute.LEXICAL,),
        ((RetrievalRoute.LEXICAL, 1),),
    )


SNAPSHOT = Snapshot(
    "snapshot-1",
    datetime(2026, 1, 3, tzinfo=UTC),
    SnapshotState.READY,
    (revision("source-a"), revision("source-b")),
)
NODES_A = (
    node("node-a1", "系统采用证据优先的分层架构。", 0, title="系统架构"),
    node("node-a2", "检索层包含词法、结构、语义三路召回。", 1),
)
NODES_B = (node("node-b1", "数据管线负责摄取与规范化。", 0, title="数据管线"),)
CANDIDATES = (
    candidate("node-a1", "系统采用证据优先的分层架构。", 0.9, "source-a"),
    candidate("node-b1", "数据管线负责摄取与规范化。", 0.7, "source-b"),
)
QUERY = Query("q1", "这个系统的架构是什么")


def build_service(
    model: StubModel | None = None,
    policy: DocumentReadingPolicy | None = None,
    snapshot: Snapshot | None = SNAPSHOT,
) -> DocumentReadingService:
    catalog = StubCatalog(
        snapshot,
        {"revision-source-a": NODES_A, "revision-source-b": NODES_B},
    )
    return DocumentReadingService(catalog, model, policy, judge_timeout_ms=1_000)


def test_read_assembles_full_documents_within_budget() -> None:
    service = build_service()

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))

    assert prepared.readiness is EvidenceReadiness.READY
    assert len(prepared.evidence) == 2
    first = prepared.evidence[0]
    assert first.view.node_id == "document:source-a"
    assert first.view.title == "source-a.md"
    assert "证据优先" in first.view.text
    assert "三路召回" in first.view.text
    assert "# 系统架构" in first.view.text
    assert prepared.distinct_source_count == 2


def test_read_drops_sources_the_judge_marks_irrelevant() -> None:
    verdict = json.dumps(
        {"files": [{"source_id": "source-a", "relevant": True},
                   {"source_id": "source-b", "relevant": False}]}
    )
    model = StubModel(verdict)
    service = build_service(model)

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))

    assert prepared.readiness is EvidenceReadiness.READY
    assert [item.view.node_id for item in prepared.evidence] == ["document:source-a"]
    assert prepared.diagnostics.below_threshold == 1


def test_read_fails_open_when_judge_errors() -> None:
    model = StubModel(error=RuntimeError("gateway down"))
    service = build_service(model)

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))

    assert len(prepared.evidence) == 2


def test_read_fails_open_on_invalid_judgment() -> None:
    model = StubModel('{"files": [{"source_id": "unknown", "relevant": true}]}')
    service = build_service(model)

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))

    assert len(prepared.evidence) == 2


def test_read_truncates_to_hit_nodes_when_doc_exceeds_budget() -> None:
    filler = "这是与问题无关的填充章节内容。" * 200
    big_nodes = (
        node("node-a1", "系统采用证据优先的分层架构。", 0, title="系统架构"),
        node("node-a2", filler, 1, title="无关章节"),
    )
    catalog = StubCatalog(
        SNAPSHOT,
        {"revision-source-a": big_nodes, "revision-source-b": NODES_B},
    )
    service = DocumentReadingService(
        catalog, None, DocumentReadingPolicy(token_budget=1_500, max_documents=1)
    )

    prepared = asyncio.run(
        service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES))
    )

    assert prepared.readiness is EvidenceReadiness.READY
    text = prepared.evidence[0].view.text
    assert "证据优先" in text
    assert "无关章节" not in text
    assert len(prepared.evidence) == 1


def test_read_raises_when_snapshot_missing() -> None:
    service = build_service(snapshot=None)

    with pytest.raises(DocumentReadError):
        asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))


def test_read_returns_insufficient_without_candidates() -> None:
    service = build_service()

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", ())))

    assert prepared.readiness is EvidenceReadiness.INSUFFICIENT
    assert prepared.evidence == ()


def test_read_skips_sources_outside_snapshot() -> None:
    service = build_service()
    stray = candidate("node-x1", "游离于快照之外的候选。", 0.95, "source-x")

    prepared = asyncio.run(
        service.read(ReadDocuments(QUERY, "snapshot-1", (stray,)))
    )

    assert prepared.readiness is EvidenceReadiness.INSUFFICIENT


def test_read_caps_document_count() -> None:
    service = build_service(
        policy=DocumentReadingPolicy(token_budget=12_000, max_documents=1)
    )

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", CANDIDATES)))

    assert [item.view.node_id for item in prepared.evidence] == ["document:source-a"]


def test_read_orders_sources_by_best_score() -> None:
    service = build_service()
    flipped = (
        candidate("node-b1", "数据管线负责摄取与规范化。", 0.95, "source-b"),
        candidate("node-a1", "系统采用证据优先的分层架构。", 0.5, "source-a"),
    )

    prepared = asyncio.run(service.read(ReadDocuments(QUERY, "snapshot-1", flipped)))

    assert prepared.evidence[0].view.node_id == "document:source-b"
    assert prepared.evidence[0].score == pytest.approx(0.95)
