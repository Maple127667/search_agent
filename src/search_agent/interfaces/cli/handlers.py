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
from search_agent.domain import (
    MemoryKind,
    MemoryProvenance,
    Query,
    QueryIntent,
    SourceKind,
)

from .dependencies import CliDependencies
from .evaluation import load_evaluation_suite


async def dispatch(
    arguments: argparse.Namespace,
    dependencies: CliDependencies,
) -> object:
    command = str(arguments.command)
    if command == "ingest":
        return await _ingest(arguments, dependencies)
    if command == "ask":
        query = Query(
            f"query-{uuid4().hex}",
            arguments.question,
            QueryIntent(arguments.intent),
            conversation_turns=tuple(arguments.history),
        )
        return await dependencies.querying.ask(
            AskQuery(query, evidence_limit=arguments.evidence_limit)
        )
    if command == "remember":
        return await dependencies.memory.remember(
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
        return await dependencies.memory.sweep()
    if command == "evaluate":
        suite = load_evaluation_suite(arguments.suite)
        return await dependencies.evaluation.run(suite, dependencies.evaluation_target)
    if command == "worker":
        if arguments.once:
            return await dependencies.worker.run_once()
        stop = asyncio.Event()
        await dependencies.worker.run(stop)
        return {"status": "stopped"}
    if command == "serve":
        await asyncio.to_thread(dependencies.serve_http)
        return {"status": "stopped"}
    raise ValueError(f"unsupported command: {command}")


async def _ingest(
    arguments: argparse.Namespace,
    dependencies: CliDependencies,
) -> object:
    paths = tuple(dict.fromkeys(Path(value).expanduser().resolve() for value in arguments.paths))
    commands = await asyncio.gather(*(_source_command(path) for path in paths))
    if arguments.skip_index:
        results = await asyncio.gather(
            *(dependencies.ingestion.ingest(command) for command in commands)
        )
        return {"ingestions": results, "index": None, "graph_job_id": None}
    return await dependencies.corpus.update(
        UpdateCorpus(
            tuple(commands),
            build_vector=dependencies.build_vector_by_default,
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
