"""Atomic active-snapshot pointer."""

from __future__ import annotations

from search_agent.domain import SnapshotState

from .database import SqliteDatabase


class SqliteSnapshotPublication:
    def __init__(self, database: SqliteDatabase) -> None:
        self._database = database

    async def publish(self, snapshot_id: str) -> None:
        with self._database.transaction() as connection:
            row = connection.execute(
                "SELECT state FROM snapshots WHERE snapshot_id = ?", (snapshot_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"unknown snapshot: {snapshot_id}")
            if row["state"] != SnapshotState.READY.value:
                raise ValueError(f"snapshot is not ready: {snapshot_id}")
            connection.execute(
                """INSERT INTO active_snapshot VALUES (1, ?)
                   ON CONFLICT(singleton) DO UPDATE SET snapshot_id=excluded.snapshot_id""",
                (snapshot_id,),
            )

    async def active_snapshot_id(self) -> str | None:
        with self._database.read() as connection:
            row = connection.execute(
                "SELECT snapshot_id FROM active_snapshot WHERE singleton = 1"
            ).fetchone()
        return None if row is None else str(row["snapshot_id"])

