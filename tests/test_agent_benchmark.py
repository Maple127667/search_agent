from __future__ import annotations

from search_agent.benchmark import run_capability_benchmark


def test_agent_capability_benchmark_passes_above_95_percent() -> None:
    report = run_capability_benchmark()

    assert report["total"] >= 20
    assert report["ok"], report
