"""Translate parsed CLI arguments into application commands."""

from __future__ import annotations

import argparse
import asyncio
import mimetypes
from pathlib import Path
from uuid import uuid4

from search_agent.application.corpus import UpdateCorpus
from search_agent.application.ingestion import IngestSource
from search_agent.application.memory import Remember
from search_agent.application.querying import AskQuery
from search_agent.bootstrap import ApplicationContainer, AppSettings
from search_agent.domain import (
    MemoryKind,
    MemoryProvenance,
    Query,
    QueryIntent,
    SourceKind,
)
from search_agent.interfaces.http import serve
from search_agent.interfaces.workers import Worker, WorkerPolicy

from .evaluation import load_evaluation_suite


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
    if command == "evaluate":
        suite = load_evaluation_suite(arguments.suite)
        return await container.evaluation.run(suite, container.evaluation_target)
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
    if command == "serve":
        await asyncio.to_thread(serve, container, settings)
        return {"status": "stopped"}
    raise ValueError(f"unsupported command: {command}")


async def _ingest(
    arguments: argparse.Namespace,
    container: ApplicationContainer,
    settings: AppSettings,
) -> object:
    paths = tuple(dict.fromkeys(Path(value).expanduser().resolve() for value in arguments.paths))
    commands = await asyncio.gather(*(_source_command(path) for path in paths))
    if arguments.skip_index:
        results = await asyncio.gather(
            *(container.ingestion.ingest(command) for command in commands)
        )
        return {"ingestions": results, "index": None, "graph_job_id": None}
    return await container.corpus.update(
        UpdateCorpus(
            tuple(commands),
            build_vector=settings.features.semantic,
            enqueue_graph=not arguments.no_graph_job,
        )
    )


async def _source_command(path: Path) -> IngestSource:
    if not path.is_file():
        raise FileNotFoundError(f"source file was not found: {path}")
    content = await asyncio.to_thread(path.read_bytes)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return IngestSource(
        path.as_uri(),
        path.name,
        media_type,
        SourceKind.FILE,
        content,
    )
