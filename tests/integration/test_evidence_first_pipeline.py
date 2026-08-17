import asyncio
import json
import math
from collections.abc import Sequence
from pathlib import Path

from search_agent.adapters.extraction import MarkdownExtractor, PlainTextExtractor
from search_agent.adapters.runtime import SystemClock, SystemTimer
from search_agent.adapters.segmentation import JiebaSegmenter
from search_agent.adapters.sqlite import (
    SqliteCatalog,
    SqliteDatabase,
    SqliteJobQueue,
    SqliteLexicalIndex,
    SqliteSnapshotPublication,
    SqliteStructuralIndex,
    SqliteVectorIndex,
)
from search_agent.application.answering import (
    AnsweringService,
    AnswerParser,
    AnswerPromptBuilder,
    AnswerStatus,
    ClaimGate,
)
from search_agent.application.corpus import CorpusService, UpdateCorpus
from search_agent.application.evidence import EvidenceReranker, EvidenceSelector, EvidenceService
from search_agent.application.indexing import IndexingService, NodeVectorizer
from search_agent.application.ingestion import (
    ExtractorRegistry,
    IngestionService,
    IngestSource,
    KnowledgeNormalizer,
)
from search_agent.application.querying import AskQuery, QueryWorkflow
from search_agent.application.retrieval import (
    LexicalRecall,
    QueryRouter,
    ReciprocalRankFusion,
    RetrievalService,
    RoutingPolicy,
    SemanticRecall,
    StructuralRecall,
)
from search_agent.domain import Query, SourceKind
from search_agent.ports import Embedding, ModelRequest, ModelResponse, TokenUsage

_TERMS = ("backup", "restore", "month", "region", "access", "rotate")


class KeywordEmbedder:
    model_id = "test-keywords-v1"
    dimensions = len(_TERMS)

    async def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]:
        values = []
        for text in texts:
            lowered = text.casefold()
            vector = tuple(float(term in lowered) for term in _TERMS)
            norm = math.sqrt(sum(value * value for value in vector)) or 1.0
            values.append(Embedding(tuple(value / norm for value in vector), self.model_id))
        return tuple(values)


class CitingAnswerModel:
    model_id = "test-citing-answer-v1"

    async def complete(self, request: ModelRequest) -> ModelResponse:
        payload = json.loads(request.messages[-1].content)
        evidence = payload["evidence"]
        selected = next(
            (item for item in evidence if "month" in item["text"].casefold()), evidence[0]
        )
        output = {
            "claims": [
                {
                    "text": "Restore tests should run every month.",
                    "citations": [
                        {
                            "evidence_id": selected["evidence_id"],
                            "quote": "Test restoration every month.",
                        }
                    ],
                }
            ]
        }
        return ModelResponse(json.dumps(output), self.model_id, TokenUsage(20, 12))


def source(uri: str, name: str, content: str) -> IngestSource:
    return IngestSource(
        uri,
        name,
        "text/markdown",
        SourceKind.FILE,
        content.encode(),
    )


def test_full_pipeline_is_cited_stable_and_retains_incremental_sources(tmp_path: Path) -> None:
    with SqliteDatabase(tmp_path / "e2e.sqlite") as database:
        catalog = SqliteCatalog(database)
        publication = SqliteSnapshotPublication(database)
        lexical = SqliteLexicalIndex(database, JiebaSegmenter())
        structural = SqliteStructuralIndex(database, JiebaSegmenter())
        vector = SqliteVectorIndex(database)
        clock = SystemClock()
        timer = SystemTimer()
        embedder = KeywordEmbedder()
        ingestion = IngestionService(
            catalog,
            clock,
            ExtractorRegistry((MarkdownExtractor(), PlainTextExtractor())),
            KnowledgeNormalizer(),
        )
        indexing = IndexingService(
            catalog,
            catalog,
            publication,
            lexical,
            structural,
            clock,
            vector=vector,
            vectorizer=NodeVectorizer(embedder),
        )
        corpus = CorpusService(
            ingestion,
            catalog,
            indexing,
            SqliteJobQueue(database, clock),
            publication,
            graph_enabled=False,
        )
        retrieval = RetrievalService(
            publication,
            (
                LexicalRecall(lexical),
                SemanticRecall(vector, embedder),
                StructuralRecall(structural),
            ),
            QueryRouter(
                RoutingPolicy(
                    enable_memory=False,
                    enable_graph=False,
                    per_route_limit=8,
                    final_limit=5,
                    max_latency_ms=1_000,
                )
            ),
            ReciprocalRankFusion(),
            timer,
        )
        evidence = EvidenceService(EvidenceReranker(None), EvidenceSelector())
        answering = AnsweringService(
            CitingAnswerModel(), AnswerPromptBuilder(), AnswerParser(), ClaimGate()
        )
        workflow = QueryWorkflow(retrieval, evidence, answering, timer)

        first = asyncio.run(
            corpus.update(
                UpdateCorpus(
                    (
                        source(
                            "file:///examples/recovery.md",
                            "Example recovery guide",
                            (
                                "# Recovery\n\nTest restoration every month.\n\n"
                                "Keep two verified backups."
                            ),
                        ),
                    )
                )
            )
        )
        second = asyncio.run(
            corpus.update(
                UpdateCorpus(
                    (
                        source(
                            "file:///examples/access.md",
                            "Example access guide",
                            "# Access\n\nRotate privileged access keys.",
                        ),
                    )
                )
            )
        )
        results = tuple(
            asyncio.run(
                workflow.ask(
                    AskQuery(
                        Query(f"query-{index}", "How often should restore tests run?")
                    )
                )
            )
            for index in range(10)
        )

    assert first.index.node_count == 3
    assert second.index.node_count == 5
    assert len(second.index.snapshot.revisions) == 2
    assert all(result.answer.status is AnswerStatus.ANSWERED for result in results)
    assert all(
        result.answer.text.startswith("Restore tests should run every month. [")
        for result in results
    )
    assert all(result.answer.gate.coverage == 1.0 for result in results)
    candidate_orders = {
        tuple(candidate.view.node_id for candidate in result.retrieval.candidates)
        for result in results
    }
    assert len(candidate_orders) == 1
    draft = results[0].answer.draft
    assert draft is not None
    cited_id = draft.claims[0].citations[0].evidence_id
    cited = next(item for item in results[0].prepared.evidence if item.evidence_id == cited_id)
    assert cited.view.locator.uri == "file:///examples/recovery.md"
    assert cited.view.locator.line_start == 3
    assert max(result.timing.total_ms for result in results) < 1_000
