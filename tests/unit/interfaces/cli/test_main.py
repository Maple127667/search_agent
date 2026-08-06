import json
from pathlib import Path

from search_agent.interfaces.cli import main


def test_cli_ingests_and_indexes_local_example(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    source = tmp_path / "example-recovery.md"
    source.write_text("# Recovery\n\nKeep two verified backups.", encoding="utf-8")
    config = tmp_path / "search-agent.toml"
    config.write_text(
        f"""
[storage]
database_path = "{(tmp_path / 'knowledge.sqlite').as_posix()}"
[models]
base_url = "https://models.example/v1"
api_key_env = "EXAMPLE_KEY"
[features]
semantic = false
graph = false
rerank = false
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("EXAMPLE_KEY", "secret")

    status = main(["--config", str(config), "ingest", str(source)])

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert status == 0
    assert output["ingestions"][0]["status"] == "created"
    assert output["index"]["node_count"] == 2
    assert output["graph_job_id"] is None


def test_cli_reports_configuration_failure(tmp_path: Path, capsys) -> None:
    status = main(["--config", str(tmp_path / "missing.toml"), "sweep-memory"])

    captured = capsys.readouterr()
    assert status == 2
    assert "could not load configuration" in captured.err
