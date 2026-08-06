import asyncio

import pytest

from search_agent.application.memory import SweepResult
from search_agent.interfaces.workers import Worker, WorkerPolicy, WorkerStatus
from search_agent.ports import Job


class QueueStub:
    def __init__(self, job: Job | None) -> None:
        self.job = job
        self.acknowledged: list[str] = []
        self.failed: list[tuple[str, str]] = []

    async def reserve(self):
        job, self.job = self.job, None
        return job

    async def acknowledge(self, job_id: str) -> None:
        self.acknowledged.append(job_id)

    async def fail(self, job_id: str, reason: str) -> None:
        self.failed.append((job_id, reason))


class MaintenanceStub:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.jobs: list[Job] = []

    async def handle(self, job: Job):
        self.jobs.append(job)
        if self.error:
            raise self.error
        return SweepResult(0, ())


def test_worker_reports_idle_and_acknowledges_success() -> None:
    idle = asyncio.run(Worker(QueueStub(None), MaintenanceStub()).run_once())
    queue = QueueStub(Job("job-1", "memory.sweep"))
    maintenance = MaintenanceStub()

    success = asyncio.run(Worker(queue, maintenance).run_once())

    assert idle.status is WorkerStatus.IDLE
    assert success.status is WorkerStatus.SUCCEEDED
    assert success.job_id == "job-1"
    assert queue.acknowledged == ["job-1"]
    assert queue.failed == []


def test_worker_fails_job_with_bounded_error() -> None:
    queue = QueueStub(Job("job-1", "memory.sweep"))
    worker = Worker(
        queue,
        MaintenanceStub(RuntimeError("x" * 100)),
        WorkerPolicy(max_error_chars=32),
    )

    result = asyncio.run(worker.run_once())

    assert result.status is WorkerStatus.FAILED
    assert result.error is not None and len(result.error) == 32
    assert queue.failed == [("job-1", result.error)]
    assert queue.acknowledged == []


def test_continuous_worker_stops_after_idle_wait() -> None:
    stop = asyncio.Event()

    async def scenario() -> None:
        worker = Worker(QueueStub(None), MaintenanceStub(), WorkerPolicy(poll_seconds=0.01))
        task = asyncio.create_task(worker.run(stop))
        await asyncio.sleep(0.02)
        stop.set()
        await task

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "policy",
    [WorkerPolicy(poll_seconds=1.0), WorkerPolicy(poll_seconds=60.0, max_error_chars=32)],
)
def test_valid_worker_policies(policy: WorkerPolicy) -> None:
    assert policy.poll_seconds > 0


@pytest.mark.parametrize(
    "values", [{"poll_seconds": 0}, {"poll_seconds": 61}, {"max_error_chars": 31}]
)
def test_rejects_invalid_worker_policy(values: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        WorkerPolicy(**values)
