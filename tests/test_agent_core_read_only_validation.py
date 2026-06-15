from pathlib import Path
import sys

from search_agent.agent_core.read_only_validation import (
    display_command,
    is_private_runtime_file,
    python_file_inventory,
    python_text_search,
    run_read_only_command,
    run_read_only_validation,
    validation_roots,
    validation_terms,
)


def _not_secret(value: str) -> bool:
    return value.startswith("secret:")


def test_validation_roots_dedupes_source_and_normalized(tmp_path: Path) -> None:
    roots = validation_roots(tmp_path, tmp_path)

    assert roots == [("source", tmp_path.resolve())]


def test_validation_terms_filters_short_duplicates_and_secrets() -> None:
    terms = validation_terms(["a", "alpha", "alpha", " secret:key ", "beta"], secret_predicate=_not_secret)

    assert terms == ["alpha", "beta"]
    assert validation_terms(["x", "secret:key"], secret_predicate=_not_secret) == ["."]


def test_python_inventory_and_text_search_are_read_only_and_skip_runtime_files(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("Alpha line\nBeta line\n", encoding="utf-8")
    (tmp_path / "index.sqlite").write_text("private", encoding="utf-8")
    (tmp_path / "cache.pyc").write_text("private", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "module.py").write_text("private", encoding="utf-8")

    inventory = python_file_inventory(tmp_path, root_kind="normalized", index_filename="index.sqlite")
    search = python_text_search(tmp_path, "alpha", root_kind="normalized", index_filename="index.sqlite")

    assert inventory["stdout_preview"] == ["docs/note.md"]
    assert search["exit_code"] == 0
    assert search["stdout_preview"] == ["docs/note.md:1:Alpha line"]
    assert is_private_runtime_file(tmp_path / "index.sqlite", index_filename="index.sqlite") is True
    assert is_private_runtime_file(tmp_path / "docs" / "note.md", index_filename="index.sqlite") is False


def test_run_read_only_validation_fallback_shape(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    (source / "control.txt").write_text("TARGET_VALUE = 10\n", encoding="utf-8")
    (normalized / "control.py.md").write_text("TARGET_VALUE mirror\n", encoding="utf-8")

    skipped = run_read_only_validation(
        normalized,
        ["TARGET_VALUE"],
        should_run=False,
        source_root=source,
        index_filename="index.sqlite",
        secret_predicate=_not_secret,
        rg_path="",
    )
    checks = run_read_only_validation(
        normalized,
        ["TARGET_VALUE"],
        should_run=True,
        source_root=source,
        index_filename="index.sqlite",
        secret_predicate=_not_secret,
        rg_path="",
    )

    assert skipped["commands"] == []
    assert [root["kind"] for root in checks["roots"]] == ["source", "normalized"]
    assert [command["label"] for command in checks["commands"]] == [
        "python file inventory fallback",
        "python text search TARGET_VALUE",
        "python file inventory fallback",
        "python text search TARGET_VALUE",
    ]
    assert checks["commands"][1]["stdout_preview"] == ["control.txt:1:TARGET_VALUE = 10"]


def test_run_read_only_command_reports_preview(tmp_path: Path) -> None:
    result = run_read_only_command(
        tmp_path,
        [sys.executable, "-c", "print('hello')"],
        label="python hello",
        root_kind="normalized",
    )

    assert result["label"] == "python hello"
    assert result["command"][1:] == ["-c", "print('hello')"]
    assert result["exit_code"] == 0
    assert result["stdout_preview"] == ["hello"]
    assert display_command(["/usr/bin/rg", "--files"]) == ["rg", "--files"]
