import pytest

from search_agent.interfaces.cli.parser import build_parser


def test_parses_ingest_ask_memory_and_worker_commands() -> None:
    parser = build_parser()

    ingest = parser.parse_args(["--config", "example.toml", "ingest", "a.md", "b.txt"])
    ask = parser.parse_args(["ask", "compare policies", "--intent", "compare"])
    remember = parser.parse_args(["remember", "Prefer concise answers", "--pinned"])
    worker = parser.parse_args(["worker", "--once", "--poll-seconds", "0.5"])
    evaluate = parser.parse_args(["evaluate", "gold.json", "--require-pass"])

    assert ingest.paths == ["a.md", "b.txt"]
    assert ask.intent == "compare"
    assert remember.pinned
    assert worker.once and worker.poll_seconds == 0.5
    assert evaluate.suite == "gold.json" and evaluate.require_pass


def test_requires_a_subcommand() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([])
