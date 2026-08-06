"""UTC wall clock and monotonic duration clock."""

from datetime import UTC, datetime
from time import perf_counter


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)


class SystemTimer:
    def monotonic(self) -> float:
        return perf_counter()

