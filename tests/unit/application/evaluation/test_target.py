import asyncio

from search_agent.application.answering import AnswerResult, AnswerStatus
from search_agent.application.evaluation import EvaluationCase, QueryWorkflowTarget
from search_agent.application.evidence import (
    EvidenceDiagnostics,
    EvidenceReadiness,
    PreparedEvidence,
)
from search_agent.application.querying import QueryResult, StageTiming
from search_agent.application.retrieval import FusedCandidate, RetrievalResult
from search_agent.domain import (
    AnswerDraft,
    Citation,
    Claim,
    Evidence,
    EvidenceView,
    GateDecision,
    GateStatus,
    Locator,
    Query,
    RetrievalPlan,
    RetrievalRoute,
)
from search_agent.ports import TokenUsage


class WorkflowStub:
    def __init__(self, result: QueryResult) -> None:
        self.result = result
        self.commands = []

    async def ask(self, command):
        self.commands.append(command)
        return self.result


def query_result() -> QueryResult:
    query = Query("q1", "What is the recovery rule?")
    view = EvidenceView(
        "node-1",
        "Keep two verified backups.",
        Locator("source-1", "revision-1", "file:///examples/recovery.md"),
    )
    candidate = FusedCandidate(
        view,
        1.0,
        (RetrievalRoute.LEXICAL,),
        ((RetrievalRoute.LEXICAL, 1),),
    )
    retrieval = RetrievalResult(
        query,
        RetrievalPlan((RetrievalRoute.LEXICAL,), final_limit=1),
        "snapshot-1",
        (candidate,),
    )
    evidence = Evidence("evidence-1", view, 1.0, (RetrievalRoute.LEXICAL,))
    prepared = PreparedEvidence(
        EvidenceReadiness.READY,
        (evidence,),
        EvidenceDiagnostics(1),
        1,
    )
    draft = AnswerDraft(
        "Keep two verified backups.",
        (Claim("claim-1", "Keep two verified backups.", (Citation("c1", "evidence-1"),)),),
    )
    answer = AnswerResult(
        AnswerStatus.ANSWERED,
        draft.text,
        GateDecision(GateStatus.PASS, 1.0),
        draft,
        "answer-fast",
        TokenUsage(100, 20),
        1,
    )
    return QueryResult(retrieval, prepared, answer, StageTiming(2.0, 3.0, 5.0, 10.0))


def test_adapts_query_result_into_metric_observation() -> None:
    workflow = WorkflowStub(query_result())
    target = QueryWorkflowTarget("fast-config", workflow)
    case = EvaluationCase("recovery", Query("eval", "Recovery?"), ("node-1",))

    observation = asyncio.run(target.run(case))

    assert target.name == "fast-config"
    assert workflow.commands[0].query is case.query
    assert observation.retrieved_node_ids == ("node-1",)
    assert observation.cited_node_ids == ("node-1",)
    assert observation.citation_coverage == 1.0
    assert observation.input_tokens == 100
    assert observation.component_ms == (
        ("retrieval", 2.0),
        ("evidence", 3.0),
        ("answering", 5.0),
    )
