from pathlib import Path

from search_agent.agent_core.source_file_reader import read_source_files, read_source_text, resolve_source_file


def _selector(text: str):
    return text, {
        "strategy": "full_source",
        "truncated": False,
        "original_chars": len(text),
        "evidence_chars": len(text),
        "selected_segments": [],
    }


def test_read_source_files_builds_direct_source_hit(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    (source / "src").mkdir()
    (source / "src" / "control.py").write_text("GAIN = 42\n", encoding="utf-8")

    hits, records = read_source_files(
        normalized,
        source,
        ["source://src/control.py"],
        reason="need live source",
        clean_path_fn=lambda value: value.removeprefix("source://"),
        evidence_text_selector=_selector,
    )

    assert records[0]["status"] == "read"
    assert records[0]["source_path"] == "src/control.py"
    assert records[0]["evidence_type"] == "runtime_code"
    assert hits[0].source_path == "src/control.py"
    assert hits[0].normalized_path == "source://src/control.py"
    assert hits[0].span == "source_file"
    assert hits[0].text == "GAIN = 42\n"
    assert hits[0].reason == "llm_requested_source_file:need live source"
    assert hits[0].collector == "read_source_files"
    assert hits[0].collector_score == 100
    assert "source_newer_than_index" in hits[0].tags


def test_read_source_files_reports_skipped_missing_not_allowed_and_errors(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    (source / "binary.bin").write_bytes(b"abc")

    hits, records = read_source_files(
        normalized,
        source,
        ["missing.md", "binary.bin"],
        reason="test",
        clean_path_fn=lambda value: value,
        evidence_text_selector=_selector,
    )

    assert hits == []
    assert records == [
        {"requested_path": "missing.md", "status": "missing"},
        {"requested_path": "binary.bin", "status": "not_allowed"},
    ]

    hits, records = read_source_files(
        normalized,
        None,
        ["a.md"],
        reason="test",
        clean_path_fn=lambda value: value,
        evidence_text_selector=_selector,
    )
    assert hits == []
    assert records == [{"status": "skipped", "reason": "no source_root", "requested_paths": ["a.md"]}]


def test_read_source_files_marks_truncated_source(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    (source / "note.md").write_text("abcdef", encoding="utf-8")

    hits, records = read_source_files(
        normalized,
        source,
        ["note.md"],
        reason="focused",
        clean_path_fn=lambda value: value,
        evidence_text_selector=lambda text: (
            text[:3],
            {
                "strategy": "focused_excerpt",
                "truncated": True,
                "original_chars": len(text),
                "evidence_chars": 3,
                "selected_segments": [],
            },
        ),
    )

    assert records[0]["strategy"] == "focused_excerpt"
    assert records[0]["truncated"] is True
    assert hits[0].text == "abc"
    assert "focused_excerpt" in hits[0].tags
    assert "source_truncated" in hits[0].tags


def test_resolve_source_file_blocks_escape_and_falls_back_to_basename(tmp_path: Path) -> None:
    source = tmp_path / "source"
    nested = source / "nested"
    nested.mkdir(parents=True)
    (nested / "target.md").write_text("target", encoding="utf-8")

    assert resolve_source_file(source, "../target.md") is None
    assert resolve_source_file(source, "target.md") == (nested / "target.md").resolve()


def test_read_source_text_decodes_utf16_and_normalizes_newlines(tmp_path: Path) -> None:
    path = tmp_path / "utf16.txt"
    path.write_bytes(b"\xff\xfe" + "alpha\r\nbeta".encode("utf-16le"))

    assert read_source_text(path) == "\ufeffalpha\nbeta"
