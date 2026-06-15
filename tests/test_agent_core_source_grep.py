from pathlib import Path
import json

from search_agent.agent_core.source_grep import (
    should_run_source_grep_after_retrieve,
    should_scan_source_grep,
    source_grep_chunk_id,
    source_grep_evidence,
    source_grep_file_allowed,
    source_grep_path_filters,
    source_grep_path_matches,
    source_newer_than_index,
    source_path_evidence_type,
)


def _preview(hit):
    return {"source_path": hit.source_path, "span": hit.span, "text": hit.text[:80]}


def test_source_grep_path_filters_and_matches() -> None:
    filters = source_grep_path_filters("请检查 src/control.py 和 docs\\guide.md")

    assert filters == ["src/control.py", "docs/guide.md"]
    assert source_grep_path_matches("src/control.py", filters) is True
    assert source_grep_path_matches("pkg/src/control.py", filters) is True
    assert source_grep_path_matches("src/other.py", filters) is False


def test_should_run_source_grep_after_retrieve_uses_fact_signals_only() -> None:
    assert should_run_source_grep_after_retrieve(
        source_root_available=False,
        has_path_filters=True,
        wants_code_snippet=True,
        wants_reference_location=True,
        wants_concrete_value=True,
        coverage_mode="comparison",
        indexed_hit_count=0,
        focus_terms=["x"],
        indexed_hits_cover_focus=False,
    ) is False
    assert should_run_source_grep_after_retrieve(
        source_root_available=True,
        has_path_filters=True,
        wants_code_snippet=False,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="direct",
        indexed_hit_count=3,
        focus_terms=[],
        indexed_hits_cover_focus=False,
    ) is True
    assert should_run_source_grep_after_retrieve(
        source_root_available=True,
        has_path_filters=False,
        wants_code_snippet=False,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="direct",
        indexed_hit_count=0,
        focus_terms=[],
        indexed_hits_cover_focus=False,
    ) is True
    assert should_run_source_grep_after_retrieve(
        source_root_available=True,
        has_path_filters=False,
        wants_code_snippet=False,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="direct",
        indexed_hit_count=3,
        focus_terms=["needle"],
        indexed_hits_cover_focus=True,
    ) is False


def test_should_scan_source_grep_for_live_source_sensitive_questions() -> None:
    assert should_scan_source_grep(
        path_filters=[],
        wants_code_snippet=True,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="direct",
    ) is True
    assert should_scan_source_grep(
        path_filters=[],
        wants_code_snippet=False,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="comparison",
    ) is True
    assert should_scan_source_grep(
        path_filters=[],
        wants_code_snippet=False,
        wants_reference_location=False,
        wants_concrete_value=False,
        coverage_mode="direct",
    ) is False


def test_source_grep_file_allowed_skips_private_hidden_and_large_files(tmp_path: Path) -> None:
    visible = tmp_path / "control.py"
    visible.write_text("ok", encoding="utf-8")
    hidden_dir = tmp_path / ".hidden"
    hidden_dir.mkdir()
    hidden = hidden_dir / "secret.py"
    hidden.write_text("no", encoding="utf-8")
    env_file = tmp_path / ".env"
    env_file.write_text("ok", encoding="utf-8")
    sqlite_file = tmp_path / "index.sqlite"
    sqlite_file.write_text("no", encoding="utf-8")
    binary = tmp_path / "image.png"
    binary.write_text("no", encoding="utf-8")

    assert source_grep_file_allowed(tmp_path, visible) is True
    assert source_grep_file_allowed(tmp_path, env_file) is False
    assert source_grep_file_allowed(tmp_path, hidden) is False
    assert source_grep_file_allowed(tmp_path, sqlite_file) is False
    assert source_grep_file_allowed(tmp_path, binary) is False
    assert source_grep_file_allowed(tmp_path / "other", visible) is False


def test_source_newer_than_index_uses_manifest_mtime(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    source_file = source / "control.py"
    source_file.write_text("ok", encoding="utf-8")

    assert source_newer_than_index(normalized, source_file, "control.py") is True

    (normalized / "control.py.manifest.json").write_text(
        json.dumps({"mtime_ns": source_file.stat().st_mtime_ns + 1}),
        encoding="utf-8",
    )
    assert source_newer_than_index(normalized, source_file, "control.py") is False

    (normalized / "control.py.manifest.json").write_text("bad json", encoding="utf-8")
    assert source_newer_than_index(normalized, source_file, "control.py") is False


def test_source_grep_evidence_scans_allowed_files_and_builds_hits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()
    (source / "control.py").write_text("before\nTARGET_VALUE = 10\nafter\n", encoding="utf-8")
    (source / "notes.md").write_text("TARGET_VALUE appears in docs\n", encoding="utf-8")
    (source / "image.png").write_text("TARGET_VALUE should not scan\n", encoding="utf-8")

    hits, result = source_grep_evidence(
        normalized,
        source,
        terms=["TARGET_VALUE"],
        path_filters=[],
        should_scan=True,
        limit=5,
        time_budget_seconds=5,
        file_budget=20,
        evidence_preview=_preview,
    )

    assert result["count"] == 2
    assert result["scanned_files"] == 2
    assert [hit.source_path for hit in hits] == ["control.py", "notes.md"]
    assert hits[0].span == "L1-L3"
    assert hits[0].evidence_type == "runtime_code"
    assert "source_newer_than_index" in hits[0].tags
    assert result["evidence"][0]["source_path"] == "control.py"


def test_source_grep_evidence_skip_shapes(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    normalized.mkdir()

    assert source_grep_evidence(normalized, None, terms=["x"], path_filters=[], should_scan=True, limit=3, time_budget_seconds=1, file_budget=1, evidence_preview=_preview)[1]["policy"] == "skipped: no source_root"
    assert source_grep_evidence(normalized, source, terms=[], path_filters=[], should_scan=True, limit=3, time_budget_seconds=1, file_budget=1, evidence_preview=_preview)[1]["policy"] == "skipped: no searchable terms"
    assert source_grep_evidence(normalized, source, terms=["x"], path_filters=[], should_scan=False, limit=3, time_budget_seconds=1, file_budget=1, evidence_preview=_preview)[1]["policy"].startswith("skipped: source is synced")


def test_source_path_evidence_type_and_chunk_id_are_stable() -> None:
    assert source_path_evidence_type("src/control.py") == "runtime_code"
    assert source_path_evidence_type("tests/test_control.py") == "test"
    assert source_path_evidence_type("config/settings.toml") == "config"
    assert source_path_evidence_type("data/items.csv") == "data"
    assert source_path_evidence_type("docs/readme.md") == "doc"
    assert source_grep_chunk_id("a.py", 1, 2, "x") == source_grep_chunk_id("a.py", 1, 2, "x")
