from datetime import UTC

from search_agent.adapters.runtime import SystemClock, SystemTimer
from search_agent.ports import ClockPort, TimerPort


def test_system_clocks_satisfy_ports() -> None:
    clock = SystemClock()
    timer = SystemTimer()

    assert isinstance(clock, ClockPort)
    assert isinstance(timer, TimerPort)
    assert clock.now().tzinfo is UTC
    assert timer.monotonic() <= timer.monotonic()

