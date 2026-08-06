"""Hot memory writes, feedback, promotion, and retention sweeps."""

from __future__ import annotations

from dataclasses import replace

from search_agent.domain import (
    MemoryItem,
    MemoryKind,
    MemoryProvenance,
    freeze_metadata,
    stable_id,
)
from search_agent.ports import ClockPort, DomainEvent, EventBusPort, MemoryStorePort

from .commands import (
    FeedbackKind,
    Forget,
    Promote,
    RecordAccess,
    RecordFeedback,
    Remember,
    Sweep,
)
from .errors import MemoryNotFoundError, MemoryStoreContractError
from .policies import MemoryPolicySet
from .results import ForgetResult, PromotionResult, SweepResult


class MemoryService:
    def __init__(
        self,
        store: MemoryStorePort,
        events: EventBusPort,
        clock: ClockPort,
        policies: MemoryPolicySet | None = None,
    ) -> None:
        self._store = store
        self._events = events
        self._clock = clock
        self._policies = policies or MemoryPolicySet()

    async def remember(self, command: Remember) -> MemoryItem:
        now = self._clock.now()
        ttl = command.ttl or self._policies.default_ttl_for(command.kind)
        item = MemoryItem(
            memory_id=stable_id(
                "memory", command.kind.value, command.provenance.value, command.content.casefold()
            ),
            kind=command.kind,
            content=command.content,
            provenance=command.provenance,
            created_at=now,
            last_accessed_at=now,
            salience=command.salience,
            confidence=command.confidence,
            priority_weight=command.priority_weight,
            evidence_ids=command.evidence_ids,
            expires_at=None if ttl is None else now + ttl,
            pinned=command.pinned,
            metadata=command.metadata,
        )
        await self._store.upsert(item)
        await self._publish("memory.remembered", item)
        return item

    async def record_access(self, command: RecordAccess) -> MemoryItem:
        item = await self._required(command.memory_id)
        policy = self._policies.retention_for(item.kind)
        updated = replace(
            item,
            last_accessed_at=self._clock.now(),
            salience=min(1.0, item.salience + policy.access_boost),
        )
        await self._store.upsert(updated)
        await self._publish("memory.accessed", updated)
        return updated

    async def record_feedback(self, command: RecordFeedback) -> MemoryItem:
        item = await self._required(command.memory_id)
        if command.feedback is FeedbackKind.HELPFUL:
            salience = min(1.0, item.salience + 0.1)
            priority = min(2.0, item.priority_weight + 0.05)
        else:
            salience = max(0.0, item.salience - 0.2)
            priority = max(0.0, item.priority_weight - 0.1)
        updated = replace(item, salience=salience, priority_weight=priority)
        await self._store.upsert(updated)
        await self._publish(
            "memory.feedback",
            updated,
            (("feedback", command.feedback.value),),
        )
        return updated

    async def forget(self, command: Forget) -> ForgetResult:
        deleted = await self._store.delete(command.memory_id)
        if deleted:
            await self._publish_id(
                "memory.deleted",
                command.memory_id,
                (("reason", command.reason),),
            )
        return ForgetResult(command.memory_id, deleted)

    async def promote(self, command: Promote) -> PromotionResult:
        source = await self._required(command.memory_id)
        metadata = freeze_metadata((*source.metadata, ("promoted_from", source.memory_id)))
        promoted = await self.remember(
            Remember(
                content=command.content or source.content,
                kind=MemoryKind.SEMANTIC,
                provenance=MemoryProvenance.DERIVED,
                salience=source.salience,
                confidence=(
                    source.confidence if command.confidence is None else command.confidence
                ),
                priority_weight=source.priority_weight,
                evidence_ids=source.evidence_ids,
                pinned=source.pinned,
                metadata=metadata,
            )
        )
        return PromotionResult(source, promoted)

    async def sweep(self, command: Sweep | None = None) -> SweepResult:
        command = command or Sweep()
        cursor: str | None = None
        observed_cursors: set[str] = set()
        scanned = 0
        deleted: list[str] = []
        now = self._clock.now()
        while True:
            page = await self._store.scan(cursor, command.page_size)
            scanned += len(page.items)
            for item in page.items:
                policy = self._policies.retention_for(item.kind)
                if item.should_forget(now, policy) and await self._store.delete(item.memory_id):
                    deleted.append(item.memory_id)
                    await self._publish_id(
                        "memory.deleted",
                        item.memory_id,
                        (("reason", "retention"),),
                    )
            if page.next_cursor is None:
                break
            if page.next_cursor in observed_cursors:
                raise MemoryStoreContractError("memory scan cursor did not advance")
            observed_cursors.add(page.next_cursor)
            cursor = page.next_cursor
        return SweepResult(scanned, tuple(deleted))

    async def _required(self, memory_id: str) -> MemoryItem:
        item = await self._store.get(memory_id)
        if item is None:
            raise MemoryNotFoundError(f"memory {memory_id!r} was not found")
        return item

    async def _publish(
        self,
        name: str,
        item: MemoryItem,
        extra: tuple[tuple[str, str], ...] = (),
    ) -> None:
        await self._publish_id(name, item.memory_id, extra)

    async def _publish_id(
        self,
        name: str,
        memory_id: str,
        extra: tuple[tuple[str, str], ...] = (),
    ) -> None:
        now = self._clock.now()
        event = DomainEvent(
            event_id=stable_id("event", name, memory_id, now.isoformat()),
            name=name,
            occurred_at=now,
            payload=freeze_metadata((("memory_id", memory_id), *extra)),
        )
        await self._events.publish((event,))
