"""Argument parser kept separate from command execution."""

from __future__ import annotations

import argparse

from search_agent.domain import MemoryKind, MemoryProvenance, QueryIntent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="search-agent")
    parser.add_argument("--config", default="search-agent.toml", help="configuration TOML path")
    parser.add_argument("--pretty", action="store_true", help="indent JSON output")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="ingest files and publish one new snapshot")
    ingest.add_argument("paths", nargs="+", help="source file paths")
    ingest.add_argument("--skip-index", action="store_true")
    ingest.add_argument("--no-graph-job", action="store_true")

    ask = commands.add_parser("ask", help="retrieve evidence and generate a cited answer")
    ask.add_argument("question")
    ask.add_argument("--intent", choices=[item.value for item in QueryIntent], default="lookup")
    ask.add_argument("--history", action="append", default=[])
    ask.add_argument("--evidence-limit", type=int)

    remember = commands.add_parser("remember", help="write an explicit assistant memory")
    remember.add_argument("content")
    remember.add_argument(
        "--kind", choices=[item.value for item in MemoryKind], default=MemoryKind.EPISODIC.value
    )
    remember.add_argument(
        "--provenance",
        choices=[item.value for item in MemoryProvenance],
        default=MemoryProvenance.USER_ASSERTED.value,
    )
    remember.add_argument("--salience", type=float, default=0.7)
    remember.add_argument("--confidence", type=float, default=0.8)
    remember.add_argument("--priority", type=float, default=1.0)
    remember.add_argument("--pinned", action="store_true")

    commands.add_parser("sweep-memory", help="apply retention and expiry policies")
    evaluate = commands.add_parser("evaluate", help="run a JSON gold suite against the query path")
    evaluate.add_argument("suite", help="evaluation suite JSON path")
    evaluate.add_argument(
        "--require-pass",
        action="store_true",
        help="exit with status 1 when a configured quality gate fails",
    )
    worker = commands.add_parser("worker", help="process background maintenance jobs")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--poll-seconds", type=float, default=1.0)
    commands.add_parser("serve", help="run the local JSON HTTP API")
    return parser
