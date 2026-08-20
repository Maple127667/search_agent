"""Narrow use-case contracts and policy available to the HTTP controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from search_agent.application.corpus import (
    BrowseCorpus,
    CorpusOverviewResult,
    CorpusUpdateResult,
    UpdateCorpus,
)
from search_agent.application.memory import Remember, SweepResult
from search_agent.application.querying import AskQuery, QueryResult
from search_agent.domain import MemoryItem
from search_agent.interfaces.workers import WorkerResult


class QueryUseCase(Protocol):
    async def ask(self, command: AskQuery) -> QueryResult: ...


class CorpusUseCase(Protocol):
    async def update(self, command: UpdateCorpus) -> CorpusUpdateResult: ...

    async def overview(self, command: BrowseCorpus) -> CorpusOverviewResult: ...


class MemoryUseCase(Protocol):
    async def remember(self, command: Remember) -> MemoryItem: ...

    async def sweep(self) -> SweepResult: ...


class WorkerUseCase(Protocol):
    async def run_once(self) -> WorkerResult: ...


@dataclass(frozen=True, slots=True)
class HttpControllerPolicy:
    """HTTP-only defaults and credentials, excluding model and storage settings."""

    api_token: str = field(default="", repr=False)
    build_vector_by_default: bool = True
