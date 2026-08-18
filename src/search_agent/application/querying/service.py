"""Compose retrieval, evidence preparation, and verified answering."""

from __future__ import annotations

from typing import Protocol

from search_agent.application.answering import AnswerResult, GenerateAnswer
from search_agent.application.evidence import (
    EvidenceReadiness,
    PreparedEvidence,
    PrepareEvidence,
    ReadDocuments,
)
from search_agent.application.retrieval import RetrievalResult, Retrieve
from search_agent.domain import QueryIntent
from search_agent.ports import TimerPort

from .commands import AskQuery
from .results import QueryResult, StageTiming


class RetrievalUseCase(Protocol):
    async def retrieve(self, command: Retrieve) -> RetrievalResult: ...


class EvidenceUseCase(Protocol):
    async def prepare(self, command: PrepareEvidence) -> PreparedEvidence: ...


class DocumentReadingUseCase(Protocol):
    async def read(self, command: ReadDocuments) -> PreparedEvidence: ...


class AnswerUseCase(Protocol):
    async def generate(self, command: GenerateAnswer) -> AnswerResult: ...


# Integrative questions are answered from whole documents, not node fragments.
_DOCUMENT_INTENTS = frozenset(
    {QueryIntent.EXPLAIN, QueryIntent.SUMMARIZE, QueryIntent.COMPARE}
)


class QueryWorkflow:
    def __init__(
        self,
        retrieval: RetrievalUseCase,
        evidence: EvidenceUseCase,
        answering: AnswerUseCase,
        timer: TimerPort,
        *,
        documents: DocumentReadingUseCase | None = None,
    ) -> None:
        self._retrieval = retrieval
        self._evidence = evidence
        self._answering = answering
        self._timer = timer
        self._documents = documents

    async def ask(self, command: AskQuery) -> QueryResult:
        started = self._timer.monotonic()
        retrieval = await self._retrieval.retrieve(Retrieve(command.query, command.plan))
        after_retrieval = self._timer.monotonic()
        evidence_limit = command.evidence_limit or retrieval.plan.final_limit
        prepared = await self._read_documents(retrieval)
        if prepared is None:
            prepared = await self._evidence.prepare(
                PrepareEvidence(
                    retrieval.query,
                    retrieval.snapshot_id,
                    retrieval.candidates,
                    limit=evidence_limit,
                    rerank=retrieval.plan.rerank,
                )
            )
        after_evidence = self._timer.monotonic()
        answer = await self._answering.generate(GenerateAnswer(retrieval.query, prepared))
        finished = self._timer.monotonic()
        return QueryResult(
            retrieval,
            prepared,
            answer,
            StageTiming(
                retrieval_ms=self._duration(started, after_retrieval),
                evidence_ms=self._duration(after_retrieval, after_evidence),
                answering_ms=self._duration(after_evidence, finished),
                total_ms=self._duration(started, finished),
            ),
        )

    async def _read_documents(self, retrieval: RetrievalResult) -> PreparedEvidence | None:
        """Document-level evidence for integrative intents; None falls back to nodes."""

        if (
            self._documents is None
            or retrieval.query.intent not in _DOCUMENT_INTENTS
            or not retrieval.candidates
        ):
            return None
        reader = self._documents
        try:
            prepared = await reader.read(
                ReadDocuments(
                    retrieval.query, retrieval.snapshot_id, retrieval.candidates
                )
            )
        except Exception:
            # Fail-safe: any document-reading failure degrades to node evidence.
            return None
        if prepared.readiness is not EvidenceReadiness.READY or not prepared.evidence:
            return None
        return prepared

    @staticmethod
    def _duration(start: float, end: float) -> float:
        return max(0.0, (end - start) * 1_000)

