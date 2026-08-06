"""CLI lifecycle: parse, compose, dispatch, serialize, close."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence

from search_agent.application.evaluation import EvaluationReport
from search_agent.bootstrap import ConfigurationError, build_container, load_settings
from search_agent.interfaces.serialization import to_primitive

from .handlers import dispatch
from .parser import build_parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        settings = load_settings(arguments.config)
        with build_container(settings) as container:
            result = asyncio.run(dispatch(arguments, container, settings))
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
