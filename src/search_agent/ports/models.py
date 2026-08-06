"""Document extraction and model inference contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from search_agent.domain import Candidate, KnowledgeNode, Source

from .dtos import Embedding, EntityProjection, ExtractedDocument, ModelRequest, ModelResponse


@runtime_checkable
class ExtractorPort(Protocol):
    @property
    def extractor_id(self) -> str: ...

    def supports(self, media_type: str, uri: str) -> bool: ...

    async def extract(self, source: Source, content: bytes) -> ExtractedDocument: ...


@runtime_checkable
class EmbedderPort(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> tuple[Embedding, ...]: ...


@runtime_checkable
class RerankerPort(Protocol):
    @property
    def model_id(self) -> str: ...

    async def rerank(
        self, query: str, candidates: Sequence[Candidate], limit: int
    ) -> tuple[Candidate, ...]: ...


@runtime_checkable
class LanguageModelPort(Protocol):
    @property
    def model_id(self) -> str: ...

    async def complete(self, request: ModelRequest) -> ModelResponse: ...


@runtime_checkable
class EntityExtractorPort(Protocol):
    @property
    def extractor_id(self) -> str: ...

    async def extract_entities(
        self, nodes: Sequence[KnowledgeNode]
    ) -> tuple[EntityProjection, ...]: ...
