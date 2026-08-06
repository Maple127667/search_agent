"""Translate parsed CLI arguments into application commands."""

from __future__ import annotations

import argparse
import asyncio
import mimetypes
from pathlib import Path
from uuid import uuid4

from search_agent.application.indexing import BuildIndex
from search_agent.application.ingestion import IngestionResult, IngestSource
from search_agent.application.memory import Remember
from search_agent.application.querying import AskQuery
from search_agent.bootstrap import ApplicationContainer, AppSettings
from search_agent.domain import (
    MemoryKind,
    MemoryProvenance,
    Query,
    QueryIntent,
    SourceKind,
    stable_id,
)
from search_agent.interfaces.workers import Worker, WorkerPolicy
from search_agent.ports import Job


async def dispatch(
    arguments: argparse.Namespace,
    container: ApplicationContainer,
    settings: AppSettings,
) -> object:
    command = str(arguments.command)
    if command == "ingest":
        return await _ingest(arguments, container, settings)
    if command == "ask":
        query = Query(
            f"query-{uuid4().hex}",
            arguments.question,
            QueryIntent(arguments.intent),
            conversation_turns=tuple(arguments.history),
        )
        return await container.querying.ask(
            AskQuery(query, evidence_limit=arguments.evidence_limit)
        )
    if command == "remember":
        return await container.memory.remember(
            Remember(
                arguments.content,
                MemoryKind(arguments.kind),
                MemoryProvenance(arguments.provenance),
                arguments.salience,
                arguments.confidence,
                arguments.priority,
                pinned=arguments.pinned,
            )
        )
    if command == "sweep-memory":
        return await container.memory.sweep()
    if command == "worker":
        worker = Worker(
            container.jobs,
            container.maintenance,
            WorkerPolicy(poll_seconds=arguments.poll_seconds),
        )
        if arguments.once:
            return await worker.run_once()
        stop = asyncio.Event()
        await worker.run(stop)
        return {"status": "stopped"}
    raise ValueError(f"unsupported command: {command}")


async def _ingest(
    arguments: argparse.Namespace,
    container: ApplicationContainer,
    settings: AppSettings,
) -> object:
    paths = tuple(dict.fromkeys(Path(value).expanduser().resolve() for value in arguments.paths))
    results = await asyncio.gather(
        *(_ingest_file(path, container) for path in paths)
    )
    if arguments.skip_index:
        return {"ingestions": results, "index": None, "graph_job_id": None}
    revisions = {
        result.source.source_id: result.revision
        for result in results
    }
    indexed = await container.indexing.build(
        BuildIndex(
            tuple(revisions[source_id] for source_id in sorted(revisions)),
            build_vector=settings.features.semantic,
        )
    )
    graph_job_id: str | None = None
    if container.graph is not None and not arguments.no_graph_job:
        graph_job_id = stable_id("job", "graph.refresh", indexed.snapshot.snapshot_id)
        await container.jobs.enqueue(
            Job(
                graph_job_id,
                "graph.refresh",
                (("snapshot_id", indexed.snapshot.snapshot_id),),
            )
        )
    return {"ingestions": results, "index": indexed, "graph_job_id": graph_job_id}


async def _ingest_file(path: Path, container: ApplicationContainer) -> IngestionResult:
    if not path.is_file():
        raise FileNotFoundError(f"source file was not found: {path}")
    content = await asyncio.to_thread(path.read_bytes)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return await container.ingestion.ingest(
        IngestSource(
            path.as_uri(),
            path.name,
            media_type,
            SourceKind.FILE,
            content,
        )
    )
