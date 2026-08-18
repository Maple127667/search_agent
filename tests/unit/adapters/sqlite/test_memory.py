import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from search_agent.adapters.segmentation import JiebaSegmenter
from search_agent.adapters.sqlite import SqliteDatabase, SqliteMemoryStore
from search_agent.domain import MemoryItem, MemoryKind, MemoryProvenance, Query
from search_agent.ports import MemoryStorePort


def item(
    memory_id: str,
    content: str,
    *,
    kind: MemoryKind = MemoryKind.WORKING,
) -> MemoryItem:
    created = datetime(2026, 1, 1, tzinfo=UTC)
    return MemoryItem(
        memory_id,
        kind,
        content,
        MemoryProvenance.USER_ASSERTED,
        created,
        created + timedelta(minutes=1),
        0.8,
        0.9,
        1.2,
        ("evidence-1",),
        created + timedelta(days=1),
        False,
        (("scope", "example"),),
    )


def test_upsert_get_search_and_delete_memory() -> None:
    with SqliteDatabase() as database:
        store = SqliteMemoryStore(database, JiebaSegmenter())
        backup = item("memory-a", "Prefer verified backup copies")
        restore = item("memory-b", "Run monthly restoration drills", kind=MemoryKind.EPISODIC)

        asyncio.run(store.upsert(backup))
        asyncio.run(store.upsert(restore))

        assert isinstance(store, MemoryStorePort)
        assert asyncio.run(store.get("memory-a")) == backup
        assert asyncio.run(store.get("missing")) is None
        assert asyncio.run(store.search(Query("q1", "verified backup"), 5)) == (backup,)
        assert asyncio.run(store.search(Query("q2", "absent"), 5)) == ()
        assert asyncio.run(store.delete("memory-a"))
        assert not asyncio.run(store.delete("memory-a"))


def test_upsert_replaces_search_document_and_scan_cursor_survives_deletion() -> None:
    with SqliteDatabase() as database:
        store = SqliteMemoryStore(database, JiebaSegmenter())
        values = [item(f"memory-{suffix}", f"old term {suffix}") for suffix in "abc"]
        for value in values:
            asyncio.run(store.upsert(value))
        replacement = item("memory-a", "new preference")
        asyncio.run(store.upsert(replacement))

        assert asyncio.run(store.search(Query("q1", "old"), 5)) == tuple(values[1:])
        first = asyncio.run(store.scan(None, 1))
        assert first.items == (replacement,)
        assert first.next_cursor == "memory-a"
        asyncio.run(store.delete("memory-a"))
        second = asyncio.run(store.scan(first.next_cursor, 5))
        assert second.items == tuple(values[1:])
        assert second.next_cursor is None


def test_scan_validates_limit_and_empty_queries() -> None:
    with SqliteDatabase() as database:
        store = SqliteMemoryStore(database, JiebaSegmenter())
        assert asyncio.run(store.search(Query("q1", "!!!"), 5)) == ()
        assert asyncio.run(store.search(Query("q2", "anything"), 0)) == ()
        with pytest.raises(ValueError, match="positive"):
            asyncio.run(store.scan(None, 0))
