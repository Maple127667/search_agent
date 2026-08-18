"""End-to-end document-mode pipeline: retrieval hits -> document evidence -> gated answer."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

from search_agent.application.answering import (
    AnsweringService,
    AnswerParser,
    AnswerPromptBuilder,
    AnswerStatus,
    ClaimGate,
)
from search_agent.application.evidence import (
    DocumentReadingPolicy,
    DocumentReadingService,
    EvidenceReadiness,
)
from search_agent.application.querying import AskQuery, QueryWorkflow
from search_agent.application.retrieval import FusedCandidate, RetrievalResult
from search_agent.domain import (
    ContentFingerprint,
    EvidenceView,
    Locator,
    NodeKind,
    Query,
    QueryIntent,
    RetrievalPlan,
    RetrievalRoute,
    Snapshot,
    SnapshotState,
    SourceRevision,
)
from search_agent.domain.knowledge import KnowledgeNode
from search_agent.ports import ModelRequest, ModelResponse


class DocumentCatalogStub:
    def __init__(self) -> None:
        self.snapshot = Snapshot(
            "snapshot-1",
            datetime(2026, 1, 3, tzinfo=UTC),
            SnapshotState.READY,
            (self._revision("source-arch"),),
        )
        self.nodes = (
            KnowledgeNode(
                "node-arch-1",
                NodeKind.SECTION,
                "系统由接口层、应用层、适配层组成,证据优先是最高优先级。",
                Locator(
                    "source-arch",
                    "revision-arch",
                    "file:///docs/system.md",
                    ("架构",),
                ),
                0,
                title="系统架构",
            ),
        )

    @staticmethod
    def _revision(source_id: str) -> SourceRevision:
        return SourceRevision(
            f"revision-{source_id.removeprefix('source-')}",
            source_id,
            ContentFingerprint("sha256", source_id.encode().hex() * 4),
            datetime(2026, 1, 2, tzinfo=UTC),
            10,
            "test-extractor",
            datetime(2026, 1, 1, tzinfo=UTC),
        )

    async def snapshot_by_id(self, snapshot_id: str) -> Snapshot | None:
        return self.snapshot

    async def nodes_by_revision(self, revision_id: str) -> tuple[KnowledgeNode, ...]:
        return self.nodes


class JudgeModelStub:
    """Marks every file relevant."""

    model_id = "stub-judge"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload = json.loads(request.messages[1].content)
        files = [
            {"source_id": item["source_id"], "relevant": True}
            for item in payload["files"]
        ]
        return ModelResponse(json.dumps({"files": files}), self.model_id)


class AnswerModelStub:
    """Cites the first supplied evidence verbatim, extracted from the prompt."""

    model_id = "stub-answer"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload = json.loads(request.messages[1].content)
        first = payload["evidence"][0]
        output = {
            "answer": "系统由接口层、应用层、适配层组成,证据优先是最高优先级。 [1]",
            "citations": [
                {"marker": 1, "evidence_id": first["evidence_id"], "quote": None}
            ],
        }
        return ModelResponse(json.dumps(output, ensure_ascii=False), self.model_id)


class RetrievalStub:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result

    async def retrieve(self, command):
        return self.result


def explain_retrieval() -> RetrievalResult:
    query = Query("q1", "这个系统的架构是什么", QueryIntent.EXPLAIN)
    plan = RetrievalPlan((RetrievalRoute.LEXICAL,), final_limit=5, rerank=False)
    candidate = FusedCandidate(
        EvidenceView(
            "node-arch-1",
            "系统由接口层、应用层、适配层组成,证据优先是最高优先级。",
            Locator("source-arch", "revision-arch", "file:///docs/system.md"),
        ),
        0.9,
        (RetrievalRoute.LEXICAL,),
        ((RetrievalRoute.LEXICAL, 1),),
    )
    return RetrievalResult(query, plan, "snapshot-1", (candidate,), total_duration_ms=5)


def test_document_pipeline_answers_from_whole_file_evidence() -> None:
    documents = DocumentReadingService(
        DocumentCatalogStub(),
        JudgeModelStub(),
        DocumentReadingPolicy(token_budget=4_000, max_documents=2),
    )
    answering = AnsweringService(
        AnswerModelStub(),
        AnswerPromptBuilder(),
        AnswerParser(),
        ClaimGate(),
    )
    workflow = QueryWorkflow(
        RetrievalStub(explain_retrieval()),
        evidence=_refuse_everything(),
        answering=answering,
        timer=_ConstantTimer(),
        documents=documents,
    )

    result = asyncio.run(
        workflow.ask(AskQuery(Query("q1", "这个系统的架构是什么")))
    )

    assert result.prepared.readiness is EvidenceReadiness.READY
    assert result.prepared.evidence[0].view.node_id == "document:source-arch"
    assert "系统架构" in result.prepared.evidence[0].view.text
    assert result.answer.status is AnswerStatus.ANSWERED
    assert "[1]" in result.answer.text
    assert result.answer.draft is not None
    assert len(result.answer.draft.citations) == 1


class _RefuseEverything:
    async def prepare(self, command):
        raise AssertionError("node-level evidence must not run for EXPLAIN intents")


def _refuse_everything() -> _RefuseEverything:
    return _RefuseEverything()


class _ConstantTimer:
    def monotonic(self) -> float:
        return 1.0
