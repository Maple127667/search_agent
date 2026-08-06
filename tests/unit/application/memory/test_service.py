import asyncio
from datetime import timedelta

import pytest

from search_agent.application.memory import (
    FeedbackKind,
    Forget,
    MemoryNotFoundError,
    MemoryService,
    Promote,
    RecordAccess,
    RecordFeedback,
    Remember,
    Sweep,
)
from search_agent.domain import MemoryKind, MemoryProvenance

from .fakes import EventBusStub, MemoryStoreStub, MutableClock


def setup() -> tuple[MemoryService, MemoryStoreStub, EventBusStub, MutableClock]:
    store = MemoryStoreStub()
    events = EventBusStub()
    clock = MutableClock()
    return MemoryService(store, events, clock), store, events, clock


def remember_command(**overrides: object) -> Remember:
    values: dict[str, object] = {
        "content": "The user prefers concise answers.",
        "kind": MemoryKind.WORKING,
        "provenance": MemoryProvenance.USER_ASSERTED,
    }
    values.update(overrides)
    return Remember(**values)  # type: ignore[arg-type]


def test_remember_is_deterministic_and_working_memory_gets_default_ttl() -> None:
    service, store, events, clock = setup()

    first = asyncio.run(service.remember(remember_command(priority_weight=1.5)))
    second = asyncio.run(service.remember(remember_command(priority_weight=1.5)))

    assert first.memory_id == second.memory_id
    assert first.expires_at == clock.value + timedelta(hours=4)
    assert first.priority_weight == 1.5
    assert len(store.items) == 1
    assert [event.name for event in events.events] == [
        "memory.remembered",
        "memory.remembered",
    ]


def test_access_and_feedback_adjust_memory_without_mutating_identity() -> None:
    service, _, _, clock = setup()
    item = asyncio.run(service.remember(remember_command(kind=MemoryKind.EPISODIC)))
    clock.value += timedelta(days=1)

    accessed = asyncio.run(service.record_access(RecordAccess(item.memory_id)))
    penalized = asyncio.run(
        service.record_feedback(RecordFeedback(item.memory_id, FeedbackKind.UNHELPFUL))
    )

    assert accessed.memory_id == item.memory_id
    assert accessed.last_accessed_at == clock.value
    assert accessed.salience > item.salience
    assert penalized.salience < accessed.salience


def test_promote_creates_derived_semantic_memory_with_lineage() -> None:
    service, _, _, _ = setup()
    source = asyncio.run(service.remember(remember_command(kind=MemoryKind.EPISODIC)))

    result = asyncio.run(service.promote(Promote(source.memory_id)))

    assert result.promoted.kind is MemoryKind.SEMANTIC
    assert result.promoted.provenance is MemoryProvenance.DERIVED
    assert ("promoted_from", source.memory_id) in result.promoted.metadata


def test_sweep_deletes_expired_memory_but_retains_pinned_items() -> None:
    service, store, events, clock = setup()
    expired = asyncio.run(service.remember(remember_command(ttl=timedelta(minutes=1))))
    pinned = asyncio.run(
        service.remember(
            remember_command(
                content="Pinned preference",
                ttl=timedelta(minutes=1),
                pinned=True,
            )
        )
    )
    clock.value += timedelta(minutes=2)

    result = asyncio.run(service.sweep(Sweep(page_size=1)))

    assert expired.memory_id in result.deleted_ids
    assert pinned.memory_id in store.items
    assert any(event.name == "memory.deleted" for event in events.events)


def test_forget_is_idempotent_and_missing_access_raises() -> None:
    service, _, events, _ = setup()
    item = asyncio.run(service.remember(remember_command()))

    first = asyncio.run(service.forget(Forget(item.memory_id, "user request")))
    second = asyncio.run(service.forget(Forget(item.memory_id, "user request")))

    assert first.deleted is True
    assert second.deleted is False
    assert [event.name for event in events.events].count("memory.deleted") == 1
    with pytest.raises(MemoryNotFoundError):
        asyncio.run(service.record_access(RecordAccess(item.memory_id)))

