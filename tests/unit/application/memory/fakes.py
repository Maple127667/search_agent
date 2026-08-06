from __future__ import annotations

from datetime import UTC, datetime

from search_agent.domain import MemoryItem, Query
from search_agent.ports import DomainEvent, MemoryPage


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 1, 1, tzinfo=UTC)

    def now(self) -> datetime:
        return self.value


class MemoryStoreStub:
    def __init__(self) -> None:
        self.items: dict[str, MemoryItem] = {}

    async def upsert(self, item: MemoryItem) -> None:
        self.items[item.memory_id] = item

    async def get(self, memory_id: str) -> MemoryItem | None:
        return self.items.get(memory_id)

    async def search(self, query: Query, limit: int) -> tuple[MemoryItem, ...]:
        return tuple(self.items.values())[:limit]

    async def delete(self, memory_id: str) -> bool:
        return self.items.pop(memory_id, None) is not None

    async def scan(self, cursor: str | None, limit: int) -> MemoryPage:
        ordered = sorted(self.items.values(), key=lambda item: item.memory_id)
        remaining = [item for item in ordered if cursor is None or item.memory_id > cursor]
        values = tuple(remaining[:limit])
        next_cursor = values[-1].memory_id if len(remaining) > len(values) else None
        return MemoryPage(values, next_cursor)


class EventBusStub:
    def __init__(self) -> None:
        self.events: list[DomainEvent] = []

    async def publish(self, events: tuple[DomainEvent, ...]) -> None:
        self.events.extend(events)
