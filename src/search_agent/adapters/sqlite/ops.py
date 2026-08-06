"""Durable domain-event log and leased background job queue."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from search_agent.domain import freeze_metadata
from search_agent.ports import ClockPort, DomainEvent, Job

from .codec import dump_pairs, load_pairs
from .database import SqliteDatabase


@dataclass(frozen=True, slots=True)
class JobQueuePolicy:
    max_attempts: int = 3
    reservation_timeout: timedelta = timedelta(minutes=5)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        if self.reservation_timeout <= timedelta(0):
            raise ValueError("reservation_timeout must be positive")


class SqliteEventBus:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    async def publish(self, events: Sequence[DomainEvent]) -> None:
        with self._database.transaction() as connection:
            connection.executemany(
                """INSERT INTO domain_events(event_id, name, occurred_at, payload_json)
                   VALUES (?, ?, ?, ?) ON CONFLICT(event_id) DO NOTHING""",
                [
                    (
                        event.event_id,
                        event.name,
                        event.occurred_at.isoformat(),
                        dump_pairs(event.payload),
                    )
                    for event in events
                ],
            )

    async def read_after(self, sequence: int = 0, limit: int = 100) -> tuple[DomainEvent, ...]:
        if sequence < 0 or limit < 1:
            raise ValueError("sequence must be non-negative and limit must be positive")
        with self._database.read() as connection:
            rows = connection.execute(
                """SELECT * FROM domain_events WHERE sequence > ?
                   ORDER BY sequence LIMIT ?""",
                (sequence, limit),
            ).fetchall()
        return tuple(self._event(row) for row in rows)

    @staticmethod
    def _event(row: sqlite3.Row) -> DomainEvent:
        return DomainEvent(
            row["event_id"],
            row["name"],
            datetime.fromisoformat(row["occurred_at"]),
            load_pairs(row["payload_json"]),
        )


class SqliteJobQueue:
    def __init__(
        self,
        database: SqliteDatabase,
        clock: ClockPort,
        policy: JobQueuePolicy | None = None,
    ) -> None:
        self._database = database
        self._clock = clock
        self._policy = policy or JobQueuePolicy()

    async def enqueue(self, job: Job) -> None:
        with self._database.transaction() as connection:
            connection.execute(
                """INSERT INTO jobs VALUES (?, ?, ?, ?, 'ready', NULL, NULL)
                   ON CONFLICT(job_id) DO NOTHING""",
                (job.job_id, job.kind, dump_pairs(job.payload), job.attempts),
            )

    async def reserve(self) -> Job | None:
        now = self._clock.now()
        expired = now - self._policy.reservation_timeout
        with self._database.transaction() as connection:
            connection.execute(
                """UPDATE jobs SET status = 'ready', reserved_at = NULL
                   WHERE status = 'reserved' AND reserved_at <= ?""",
                (expired.isoformat(),),
            )
            row = connection.execute(
                """SELECT * FROM jobs WHERE status = 'ready' AND attempts < ?
                   ORDER BY rowid LIMIT 1""",
                (self._policy.max_attempts,),
            ).fetchone()
            if row is None:
                return None
            attempts = int(row["attempts"]) + 1
            connection.execute(
                """UPDATE jobs SET status = 'reserved', attempts = ?, reserved_at = ?,
                   last_error = NULL WHERE job_id = ?""",
                (attempts, now.isoformat(), row["job_id"]),
            )
        return Job(row["job_id"], row["kind"], load_pairs(row["payload_json"]), attempts)

    async def acknowledge(self, job_id: str) -> None:
        with self._database.transaction() as connection:
            result = connection.execute(
                """UPDATE jobs SET status = 'completed', reserved_at = NULL
                   WHERE job_id = ? AND status = 'reserved'""",
                (job_id,),
            )
        if result.rowcount != 1:
            raise LookupError(f"job is not reserved: {job_id}")

    async def fail(self, job_id: str, reason: str) -> None:
        reason = reason.strip()
        if not reason:
            raise ValueError("failure reason must not be blank")
        with self._database.transaction() as connection:
            row = connection.execute(
                "SELECT attempts FROM jobs WHERE job_id = ? AND status = 'reserved'",
                (job_id,),
            ).fetchone()
            if row is None:
                raise LookupError(f"job is not reserved: {job_id}")
            status = "dead" if row["attempts"] >= self._policy.max_attempts else "ready"
            connection.execute(
                """UPDATE jobs SET status = ?, reserved_at = NULL, last_error = ?
                   WHERE job_id = ?""",
                (status, reason, job_id),
            )

    async def status(self, job_id: str) -> tuple[str, str | None] | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT status, last_error FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return None if row is None else (str(row["status"]), row["last_error"])


def event_payload(**values: str) -> tuple[tuple[str, str], ...]:
    """Convenience boundary normalizer used by operational adapters."""

    return freeze_metadata(values)
