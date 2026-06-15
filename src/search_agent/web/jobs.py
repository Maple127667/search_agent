from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Condition, Thread
from typing import Any, Callable
import traceback
import uuid


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class Job:
    job_id: str
    type: str
    status: str = "queued"
    options: dict[str, Any] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel_requested: bool = False
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "type": self.type,
            "status": self.status,
            "options": self.options,
            "logs": self.logs,
            "events": self.events,
            "result": self.result,
            "error": self.error,
            "cancel_requested": self.cancel_requested,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobManager:
    def __init__(self, *, worker_count: int = 1) -> None:
        self._condition = Condition()
        self._jobs: dict[str, Job] = {}
        self._queue: deque[tuple[str, Callable[[Job], dict[str, Any]]]] = deque()
        self._workers = [
            Thread(target=self._run, daemon=True, name=f"search-agent-job-{index + 1}")
            for index in range(max(1, worker_count))
        ]
        for worker in self._workers:
            worker.start()

    def submit(self, job_type: str, fn: Callable[[], dict[str, Any]], *, options: dict[str, Any] | None = None) -> Job:
        return self.submit_with_job(job_type, lambda _job: fn(), options=options)

    def submit_with_job(
        self,
        job_type: str,
        fn: Callable[[Job], dict[str, Any]],
        *,
        options: dict[str, Any] | None = None,
    ) -> Job:
        job = Job(job_id=uuid.uuid4().hex, type=job_type, options=options or {})
        with self._condition:
            self._jobs[job.job_id] = job
            self._queue.append((job.job_id, fn))
            self._condition.notify()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._condition:
            return self._jobs.get(job_id)

    def list_jobs(self) -> list[Job]:
        with self._condition:
            return sorted(self._jobs.values(), key=lambda item: item.created_at, reverse=True)

    def cancel(self, job_id: str) -> Job | None:
        with self._condition:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = utc_now()
                self._queue = deque(item for item in self._queue if item[0] != job_id)
            elif job.status == "running":
                job.cancel_requested = True
                job.logs.append("Cancel requested; running task will finish current operation.")
            return job

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._queue:
                    self._condition.wait()
                job_id, fn = self._queue.popleft()
                job = self._jobs[job_id]
                if job.status == "cancelled":
                    continue
                job.status = "running"
                job.started_at = utc_now()
                job.logs.append("Job started.")
            try:
                result = fn(job)
            except Exception as exc:  # defensive boundary for background jobs
                with self._condition:
                    job.status = "failed"
                    job.error = f"{exc}\n{traceback.format_exc(limit=5)}"
                    job.finished_at = utc_now()
                    job.logs.append("Job failed.")
            else:
                with self._condition:
                    if job.cancel_requested:
                        job.logs.append("Cancel was requested, but task completed before cooperative cancellation.")
                    job.status = "completed"
                    job.result = result
                    job.finished_at = utc_now()
                    job.logs.append("Job completed.")
