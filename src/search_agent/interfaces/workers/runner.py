"""Lease one durable job at a time and report explicit worker outcomes."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from search_agent.application.maintenance.service import MaintenanceResult
from search_agent.ports import Job, JobQueuePort


class MaintenanceUseCase(Protocol):
    async def handle(self, job: Job) -> MaintenanceResult: ...


@dataclass(frozen=True, slots=True)
class WorkerPolicy:
    poll_seconds: float = 1.0
    max_error_chars: int = 1_000

    def __post_init__(self) -> None:
        if not 0.0 < self.poll_seconds <= 60.0:
            raise ValueError("poll_seconds must be within (0, 60]")
        if self.max_error_chars < 32:
            raise ValueError("max_error_chars must be at least 32")


class WorkerStatus(StrEnum):
    IDLE = "idle"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class WorkerResult:
    status: WorkerStatus
    job_id: str | None = None
    error: str | None = None


class Worker:
    def __init__(
        self,
        queue: JobQueuePort,
        maintenance: MaintenanceUseCase,
        policy: WorkerPolicy | None = None,
    ) -> None:
        self._queue = queue
        self._maintenance = maintenance
        self._policy = policy or WorkerPolicy()

    async def run_once(self) -> WorkerResult:
        job = await self._queue.reserve()
        if job is None:
            return WorkerResult(WorkerStatus.IDLE)
        try:
            await self._maintenance.handle(job)
            await self._queue.acknowledge(job.job_id)
            return WorkerResult(WorkerStatus.SUCCEEDED, job.job_id)
        except Exception as error:
            reason = f"{type(error).__name__}: {error}"[: self._policy.max_error_chars]
            await self._queue.fail(job.job_id, reason)
            return WorkerResult(WorkerStatus.FAILED, job.job_id, reason)

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            result = await self.run_once()
            if result.status is WorkerStatus.IDLE:
                with suppress(TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=self._policy.poll_seconds)
