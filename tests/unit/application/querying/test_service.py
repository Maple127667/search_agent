import asyncio

import pytest

from search_agent.application.answering import AnswerResult, AnswerStatus
from search_agent.application.evidence import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from search_agent.application.querying import AskQuery, QueryWorkflow
from search_agent.application.retrieval import FusedCandidate, RetrievalResult
from search_agent.domain import (
    EvidenceView,
    GateDecision,
    GateStatus,
    Locator,
    Query,
    QueryIntent,
    RetrievalPlan,
    RetrievalRoute,
)


class SequenceTimer:
    def __init__(self, *values: float) -> None:
        self.values = list(values)

    def monotonic(self) -> float:
        return self.values.pop(0)


def retrieval_result() -> RetrievalResult:
    query = Query("q1", "compare recovery policies", QueryIntent.COMPARE)
    plan = RetrievalPlan(
        (RetrievalRoute.LEXICAL, RetrievalRoute.SEMANTIC), final_limit=2, rerank=False
    )
    candidate = FusedCandidate(
        EvidenceView(
            "node-1",
            "Keep verified backups.",
            Locator("source-1", "revision-1", "file:///examples/recovery.md"),
        ),
        0.9,
        (RetrievalRoute.LEXICAL,),
        ((RetrievalRoute.LEXICAL, 1),),
    )
    return RetrievalResult(query, plan, "snapshot-1", (candidate,), total_duration_ms=10)


class RetrievalStub:
    def __init__(self, result: RetrievalResult) -> None:
        self.result = result
        self.commands = []

    async def retrieve(self, command):
        self.commands.append(command)
        return self.result


class EvidenceStub:
    def __init__(self) -> None:
        self.commands = []
        self.result = PreparedEvidence(
            EvidenceReadiness.INSUFFICIENT,
            (),
            EvidenceDiagnostics(1),
            1,
        )

    async def prepare(self, command):
        self.commands.append(command)
        return self.result


class AnswerStub:
    def __init__(self) -> None:
        self.commands = []

    async def generate(self, command):
        self.commands.append(command)
        return AnswerResult(
            AnswerStatus.NEED_MORE_EVIDENCE,
            "Insufficient evidence.",
            GateDecision(GateStatus.NEED_MORE_EVIDENCE, 0.0),
        )


def test_workflow_composes_analyzed_query_and_records_stage_timings() -> None:
    retrieved = retrieval_result()
    retrieval = RetrievalStub(retrieved)
    evidence = EvidenceStub()
    answering = AnswerStub()
    workflow = QueryWorkflow(
        retrieval,
        evidence,
        answering,
        SequenceTimer(1.0, 1.01, 1.014, 1.034),
    )
    original = Query("original", "compare recovery policies")

    result = asyncio.run(workflow.ask(AskQuery(original, evidence_limit=1)))

    assert retrieval.commands[0].query is original
    assert evidence.commands[0].query is retrieved.query
    assert evidence.commands[0].limit == 1
    assert not evidence.commands[0].rerank
    assert answering.commands[0].query is retrieved.query
    assert result.answer.status is AnswerStatus.NEED_MORE_EVIDENCE
    assert result.timing.retrieval_ms == pytest.approx(10.0)
    assert result.timing.evidence_ms == pytest.approx(4.0)
    assert result.timing.answering_ms == pytest.approx(20.0)
    assert result.timing.total_ms == pytest.approx(34.0)


def test_defaults_evidence_limit_to_retrieval_plan() -> None:
    retrieved = retrieval_result()
    evidence = EvidenceStub()
    workflow = QueryWorkflow(
        RetrievalStub(retrieved),
        evidence,
        AnswerStub(),
        SequenceTimer(2.0, 2.0, 2.0, 2.0),
    )

    asyncio.run(workflow.ask(AskQuery(Query("q1", "question"))))

    assert evidence.commands[0].limit == retrieved.plan.final_limit


def document_ready() -> PreparedEvidence:
    from search_agent.domain import Evidence, EvidenceView, Locator, RetrievalRoute

    view = EvidenceView(
        "document:source-1",
        "Whole document text for integrative answers.",
        Locator("source-1", "revision-1", "file:///examples/recovery.md"),
        title="recovery.md",
    )
    return PreparedEvidence(
        EvidenceReadiness.READY,
        (Evidence("evidence-1", view, 0.9, (RetrievalRoute.LEXICAL,)),),
        EvidenceDiagnostics(1),
        1,
    )


class DocumentStub:
    def __init__(
        self,
        result: PreparedEvidence | None = None,
        error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error = error
        self.commands = []

    async def read(self, command):
        self.commands.append(command)
        if self.error is not None:
            raise self.error
        return self.result


def test_document_intent_uses_document_reader_instead_of_node_evidence() -> None:
    retrieved = retrieval_result()  # COMPARE intent
    evidence = EvidenceStub()
    documents = DocumentStub(document_ready())
    workflow = QueryWorkflow(
        RetrievalStub(retrieved),
        evidence,
        AnswerStub(),
        SequenceTimer(1.0, 1.01, 1.02, 1.03),
        documents=documents,
    )

    result = asyncio.run(workflow.ask(AskQuery(Query("q1", "compare recovery policies"))))

    assert len(documents.commands) == 1
    assert documents.commands[0].candidates is retrieved.candidates
    assert evidence.commands == []
    assert result.prepared.evidence[0].view.node_id == "document:source-1"


def test_document_read_failure_falls_back_to_node_evidence() -> None:
    retrieved = retrieval_result()  # COMPARE intent
    evidence = EvidenceStub()
    documents = DocumentStub(error=RuntimeError("catalog offline"))
    workflow = QueryWorkflow(
        RetrievalStub(retrieved),
        evidence,
        AnswerStub(),
        SequenceTimer(1.0, 1.01, 1.02, 1.03),
        documents=documents,
    )

    asyncio.run(workflow.ask(AskQuery(Query("q1", "compare recovery policies"))))

    assert len(documents.commands) == 1
    assert len(evidence.commands) == 1


def test_insufficient_document_evidence_falls_back_to_nodes() -> None:
    retrieved = retrieval_result()  # COMPARE intent
    evidence = EvidenceStub()
    documents = DocumentStub(
        PreparedEvidence(
            EvidenceReadiness.INSUFFICIENT, (), EvidenceDiagnostics(1), 0
        )
    )
    workflow = QueryWorkflow(
        RetrievalStub(retrieved),
        evidence,
        AnswerStub(),
        SequenceTimer(1.0, 1.01, 1.02, 1.03),
        documents=documents,
    )

    asyncio.run(workflow.ask(AskQuery(Query("q1", "compare recovery policies"))))

    assert len(evidence.commands) == 1


def test_lookup_intent_stays_on_node_evidence() -> None:
    retrieved = retrieval_result()
    lookup = RetrievalResult(
        Query("q1", "how often is the drill", QueryIntent.LOOKUP),
        retrieved.plan,
        "snapshot-1",
        retrieved.candidates,
        total_duration_ms=5,
    )
    evidence = EvidenceStub()
    documents = DocumentStub(document_ready())
    workflow = QueryWorkflow(
        RetrievalStub(lookup),
        evidence,
        AnswerStub(),
        SequenceTimer(1.0, 1.01, 1.02, 1.03),
        documents=documents,
    )

    asyncio.run(workflow.ask(AskQuery(Query("q1", "how often is the drill"))))

    assert documents.commands == []
    assert len(evidence.commands) == 1
