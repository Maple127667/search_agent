"""CLI lifecycle: parse, compose, dispatch, serialize, close."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from functools import partial

from search_agent.application.evaluation import EvaluationReport
from search_agent.bootstrap import ConfigurationError, build_container, load_settings
from search_agent.interfaces.http import ApiController, HttpControllerPolicy, serve
from search_agent.interfaces.serialization import to_primitive
from search_agent.interfaces.workers import Worker, WorkerPolicy

from .dependencies import CliDependencies
from .handlers import dispatch
from .parser import build_parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        settings = load_settings(arguments.config)
        with build_container(settings) as container:
            worker = Worker(
                container.jobs,
                container.maintenance,
                WorkerPolicy(poll_seconds=getattr(arguments, "poll_seconds", 1.0)),
            )
            controller = ApiController(
                container.querying,
                container.corpus,
                container.memory,
                worker,
                HttpControllerPolicy(
                    api_token=settings.server.api_token,
                    build_vector_by_default=settings.features.semantic,
                ),
            )
            dependencies = CliDependencies(
                ingestion=container.ingestion,
                corpus=container.corpus,
                querying=container.querying,
                memory=container.memory,
                evaluation=container.evaluation,
                evaluation_target=container.evaluation_target,
                worker=worker,
                serve_http=partial(
                    serve,
                    controller,
                    host=settings.server.host,
                    port=settings.server.port,
                    max_body_bytes=settings.server.max_body_bytes,
                ),
                build_vector_by_default=settings.features.semantic,
            )
            result = asyncio.run(dispatch(arguments, dependencies))
        print(
            json.dumps(
                to_primitive(result),
                ensure_ascii=False,
                indent=2 if arguments.pretty else None,
                separators=None if arguments.pretty else (",", ":"),
            )
        )
        if (
            arguments.command == "evaluate"
            and arguments.require_pass
            and isinstance(result, EvaluationReport)
            and not result.passed
        ):
            return 1
        return 0
    except (ConfigurationError, ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
