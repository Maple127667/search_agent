"""The sole composition root for application services and infrastructure."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.adapters.extraction import (
    DocxExtractor,
    ExcelExtractor,
    JsonExtractor,
    MarkdownExtractor,
    PdfExtractor,
    PlainTextExtractor,
)
from search_agent.adapters.models import (
    ChatModelConfig,
    EmbeddingModelConfig,
    OpenAICompatibleChatModel,
    OpenAICompatibleEmbedder,
    StructuredEntityExtractor,
    StructuredModelReranker,
    TransportConfig,
    UrllibJsonTransport,
)
from search_agent.adapters.runtime import SystemClock, SystemTimer
from search_agent.adapters.sqlite import (
    SqliteCatalog,
    SqliteDatabase,
    SqliteEntityProjectionStore,
    SqliteEventBus,
    SqliteGraphStore,
    SqliteJobQueue,
    SqliteLexicalIndex,
    SqliteMemoryStore,
    SqliteSnapshotPublication,
    SqliteStructuralIndex,
    SqliteVectorIndex,
)
from search_agent.application.answering import (
    AnsweringService,
    AnswerParser,
    AnswerPromptBuilder,
    ClaimGate,
)
from search_agent.application.corpus import CorpusService
from search_agent.application.evaluation import (
    EvaluationRunner,
    MetricCalculator,
    QueryWorkflowTarget,
    ReportBuilder,
)
from search_agent.application.evidence import EvidenceReranker, EvidenceSelector, EvidenceService
from search_agent.application.graph import EntityGraphBuilder, GraphService
from search_agent.application.indexing import IndexingService, NodeVectorizer
from search_agent.application.ingestion import (
    ExtractorRegistry,
    IngestionService,
    KnowledgeNormalizer,
)
from search_agent.application.maintenance import MaintenanceService
from search_agent.application.memory import MemoryService
from search_agent.application.querying import QueryWorkflow
from search_agent.application.retrieval import (
    GraphExpander,
    LexicalRecall,
    MemoryRecall,
    QueryRouter,
    RecallRoute,
    ReciprocalRankFusion,
    RetrievalService,
    RoutingPolicy,
    SemanticRecall,
    StructuralRecall,
)

from .settings import AppSettings


@dataclass(slots=True)
class ApplicationContainer:
    database: SqliteDatabase
    ingestion: IngestionService
    corpus: CorpusService
    indexing: IndexingService
    querying: QueryWorkflow
    evaluation: EvaluationRunner
    evaluation_target: QueryWorkflowTarget
    memory: MemoryService
    graph: GraphService | None
    maintenance: MaintenanceService
    jobs: SqliteJobQueue

    def close(self) -> None:
        self.database.close()

    def __enter__(self) -> ApplicationContainer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_container(settings: AppSettings) -> ApplicationContainer:
    database = SqliteDatabase(settings.storage.database_path)
    catalog = SqliteCatalog(database)
    publication = SqliteSnapshotPublication(database)
    lexical = SqliteLexicalIndex(database)
    structural = SqliteStructuralIndex(database)
    vector = SqliteVectorIndex(database)
    memory_store = SqliteMemoryStore(database)
    graph_store = SqliteGraphStore(database)
    projections = SqliteEntityProjectionStore(database)
    clock = SystemClock()
    timer = SystemTimer()
    events = SqliteEventBus(database)
    jobs = SqliteJobQueue(database, clock)

    transport = UrllibJsonTransport(
        TransportConfig(
            settings.models.base_url,
            settings.models.api_key,
            timeout_seconds=settings.models.timeout_seconds,
        )
    )
    answer_model = OpenAICompatibleChatModel(
        transport,
        ChatModelConfig(
            settings.models.answer_model,
            settings.models.structured_output,
        ),
    )
    embedder = OpenAICompatibleEmbedder(
        transport,
        EmbeddingModelConfig(
            settings.models.embedding_model,
            settings.models.embedding_dimensions,
            batch_size=settings.models.embedding_batch_size,
            send_dimensions=settings.models.embedding_send_dimensions,
        ),
    )

    ingestion = IngestionService(
        catalog,
        clock,
        ExtractorRegistry(
            (
                MarkdownExtractor(),
                JsonExtractor(),
                DocxExtractor(),
                PdfExtractor(),
                ExcelExtractor(),
                PlainTextExtractor(),
            )
        ),
        KnowledgeNormalizer(),
    )
    vectorizer = NodeVectorizer(embedder) if settings.features.semantic else None
    indexing = IndexingService(
        catalog,
        catalog,
        publication,
        lexical,
        structural,
        clock,
        vector=vector if vectorizer else None,
        vectorizer=vectorizer,
    )

    routes: list[RecallRoute] = [LexicalRecall(lexical)]
    if settings.features.semantic:
        routes.append(SemanticRecall(vector, embedder))
    if settings.features.structural:
        routes.append(StructuralRecall(structural))
    if settings.features.memory:
        routes.append(MemoryRecall(memory_store))
    graph_expander = GraphExpander(graph_store, catalog) if settings.features.graph else None
    router = QueryRouter(
        RoutingPolicy(
            enable_semantic=settings.features.semantic,
            enable_structural=settings.features.structural,
            enable_memory=settings.features.memory,
            enable_graph=settings.features.graph,
            per_route_limit=settings.retrieval.per_route_limit,
            final_limit=settings.retrieval.final_limit,
            max_latency_ms=settings.retrieval.max_latency_ms,
        )
    )
    retrieval = RetrievalService(
        publication,
        routes,
        router,
        ReciprocalRankFusion(),
        timer,
        graph=graph_expander,
    )
    reranker = None
    if settings.features.rerank:
        rerank_model = OpenAICompatibleChatModel(
            transport,
            ChatModelConfig(
                settings.models.rerank_model,
                settings.models.structured_output,
            ),
        )
        reranker = StructuredModelReranker(rerank_model)
    evidence = EvidenceService(EvidenceReranker(reranker), EvidenceSelector())
    answering = AnsweringService(
        answer_model,
        AnswerPromptBuilder(),
        AnswerParser(),
        ClaimGate(),
    )
    querying = QueryWorkflow(retrieval, evidence, answering, timer)
    evaluation = EvaluationRunner(timer, MetricCalculator(), ReportBuilder())
    evaluation_target = QueryWorkflowTarget(
        f"answer={settings.models.answer_model};rerank={settings.models.rerank_model}",
        querying,
    )
    memory = MemoryService(memory_store, events, clock)

    graph: GraphService | None = None
    if settings.features.graph:
        entity_model = OpenAICompatibleChatModel(
            transport,
            ChatModelConfig(
                settings.models.entity_model,
                settings.models.structured_output,
            ),
        )
        graph = GraphService(
            StructuredEntityExtractor(entity_model),
            projections,
            graph_store,
            EntityGraphBuilder(),
        )
    corpus = CorpusService(
        ingestion,
        catalog,
        indexing,
        jobs,
        publication,
        graph_enabled=settings.features.graph,
    )
    maintenance = MaintenanceService(catalog, catalog, memory, graph)
    return ApplicationContainer(
        database,
        ingestion,
        corpus,
        indexing,
        querying,
        evaluation,
        evaluation_target,
        memory,
        graph,
        maintenance,
        jobs,
    )
