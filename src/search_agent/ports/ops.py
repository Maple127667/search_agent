"""Time, events, and background job contracts."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from .dtos import DomainEvent, Job


@runtime_checkable
class ClockPort(Protocol):
    def now(self) -> datetime: ...


@runtime_checkable
class TimerPort(Protocol):
    def monotonic(self) -> float: ...


@runtime_checkable
class EventBusPort(Protocol):
    async def publish(self, events: Sequence[DomainEvent]) -> None: ...


@runtime_checkable
class JobQueuePort(Protocol):
    async def enqueue(self, job: Job) -> None: ...

    async def reserve(self) -> Job | None: ...

    async def acknowledge(self, job_id: str) -> None: ...

    async def fail(self, job_id: str, reason: str) -> None: ...
