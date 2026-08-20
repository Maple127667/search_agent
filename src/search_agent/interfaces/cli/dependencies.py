"""Explicit use-case dependencies available to the CLI command dispatcher."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from search_agent.application.corpus import CorpusUpdateResult, UpdateCorpus
from search_agent.application.evaluation import (
    EvaluationReport,
    EvaluationSuite,
    EvaluationTarget,
)
from search_agent.application.ingestion import IngestionResult, IngestSource
from search_agent.application.memory import Remember, SweepResult
from search_agent.application.querying import AskQuery, QueryResult
from search_agent.domain import MemoryItem
from search_agent.interfaces.workers import WorkerResult


class IngestionUseCase(Protocol):
    async def ingest(self, command: IngestSource) -> IngestionResult: ...


class CorpusUseCase(Protocol):
    async def update(self, command: UpdateCorpus) -> CorpusUpdateResult: ...


class QueryUseCase(Protocol):
    async def ask(self, command: AskQuery) -> QueryResult: ...


class MemoryUseCase(Protocol):
    async def remember(self, command: Remember) -> MemoryItem: ...

    async def sweep(self) -> SweepResult: ...


class EvaluationUseCase(Protocol):
    async def run(
        self, suite: EvaluationSuite, target: EvaluationTarget
    ) -> EvaluationReport: ...


class WorkerUseCase(Protocol):
    async def run_once(self) -> WorkerResult: ...

    async def run(self, stop: asyncio.Event) -> None: ...


@dataclass(frozen=True, slots=True)
class CliDependencies:
    """Bounded CLI capabilities; infrastructure resources are intentionally excluded."""

    ingestion: IngestionUseCase
    corpus: CorpusUseCase
    querying: QueryUseCase
    memory: MemoryUseCase
    evaluation: EvaluationUseCase
    evaluation_target: EvaluationTarget
    worker: WorkerUseCase
    serve_http: Callable[[], None]
    build_vector_by_default: bool
