import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from search_agent.adapters.sqlite import (
    JobQueuePolicy,
    SqliteDatabase,
    SqliteEventBus,
    SqliteJobQueue,
)
from search_agent.ports import DomainEvent, EventBusPort, Job, JobQueuePort


class MutableClock:
    def __init__(self) -> None:
        self.value = datetime(2026, 1, 1, tzinfo=UTC)

    def now(self) -> datetime:
        return self.value


def test_event_log_is_ordered_and_idempotent() -> None:
    with SqliteDatabase() as database:
        events = SqliteEventBus(database)
        first = DomainEvent(
            "event-1", "memory.created", datetime(2026, 1, 1, tzinfo=UTC), (("id", "a"),)
        )
        second = DomainEvent(
            "event-2", "memory.deleted", datetime(2026, 1, 2, tzinfo=UTC), (("id", "b"),)
        )

        assert isinstance(events, EventBusPort)
        asyncio.run(events.publish((first, second, first)))
        assert asyncio.run(events.read_after()) == (first, second)
        assert asyncio.run(events.read_after(1, 1)) == (second,)
        with pytest.raises(ValueError):
            asyncio.run(events.read_after(-1))


def test_job_queue_retries_then_dead_letters() -> None:
    with SqliteDatabase() as database:
        clock = MutableClock()
        queue = SqliteJobQueue(database, clock, JobQueuePolicy(max_attempts=2))
        job = Job("job-1", "graph.build", (("snapshot_id", "snapshot-1"),))

        assert isinstance(queue, JobQueuePort)
        asyncio.run(queue.enqueue(job))
        asyncio.run(queue.enqueue(job))
        first = asyncio.run(queue.reserve())
        assert first is not None and first.attempts == 1
        asyncio.run(queue.fail(first.job_id, "transient"))
        second = asyncio.run(queue.reserve())
        assert second is not None and second.attempts == 2
        asyncio.run(queue.fail(second.job_id, "still broken"))
        assert asyncio.run(queue.reserve()) is None
        assert asyncio.run(queue.status("job-1")) == ("dead", "still broken")


def test_job_acknowledgement_and_expired_lease_recovery() -> None:
    with SqliteDatabase() as database:
        clock = MutableClock()
        queue = SqliteJobQueue(
            database,
            clock,
            JobQueuePolicy(max_attempts=3, reservation_timeout=timedelta(minutes=1)),
        )
        asyncio.run(queue.enqueue(Job("job-1", "index.build")))
        first = asyncio.run(queue.reserve())
        assert first is not None
        assert asyncio.run(queue.reserve()) is None

        clock.value += timedelta(minutes=2)
        recovered = asyncio.run(queue.reserve())
        assert recovered is not None and recovered.attempts == 2
        asyncio.run(queue.acknowledge(recovered.job_id))
        assert asyncio.run(queue.status("job-1")) == ("completed", None)
        with pytest.raises(LookupError):
            asyncio.run(queue.acknowledge("job-1"))
        with pytest.raises(LookupError):
            asyncio.run(queue.fail("missing", "reason"))
        with pytest.raises(ValueError):
            asyncio.run(queue.fail("missing", " "))
