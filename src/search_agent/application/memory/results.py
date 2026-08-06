"""Memory lifecycle outcomes."""

from __future__ import annotations

from dataclasses import dataclass

from search_agent.domain import MemoryItem


@dataclass(frozen=True, slots=True)
class ForgetResult:
    memory_id: str
    deleted: bool


@dataclass(frozen=True, slots=True)
class SweepResult:
    scanned: int
    deleted_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PromotionResult:
    source: MemoryItem
    promoted: MemoryItem

