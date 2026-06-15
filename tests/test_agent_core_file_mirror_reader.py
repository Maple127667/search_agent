from pathlib import Path

import pytest

from search_agent.agent_core.file_mirror_reader import read_file_mirror, read_file_mirrors


def _selector(text: str):
    return text, {
        "strategy": "full_mirror",
        "truncated": False,
        "original_chars": len(text),
        "evidence_chars": len(text),
        "selected_segments": [],
    }


def test_read_file_mirror_builds_file_level_search_hit(tmp_path: Path) -> None:
    mirror = tmp_path / "docs" / "note.md"
    mirror.parent.mkdir()
    mirror.write_text("mirror text", encoding="utf-8")

    hit, record = read_file_mirror(
        tmp_path,
        {
            "source_path": "note.md",
            "normalized_path": "docs/note.md",
            "confidence": 88,
            "summary": "Note summary",
            "tags": ["doc", "doc"],
            "evidence_type": "doc",
            "reason": "llm requested file mirror",
        },
        threshold=50,
        evidence_text_selector=_selector,
    )

    assert hit is not None
    assert record is not None
    assert record["status"] == "read"
    assert record["size"] == len("mirror text")
    assert hit.source_path == "note.md"
    assert hit.span == "file_mirror"
    assert hit.text == "mirror text"
    assert hit.score == 508
    assert hit.collector == "read_file_mirrors"
    assert hit.collector_score == 88
    assert hit.tags == ["doc", "file_mirror", "confidence:88"]
    assert hit.chunk_id.startswith("file_mirror:")


def test_read_file_mirror_reports_missing_escape_and_source_uri(tmp_path: Path) -> None:
    for candidate, expected_status in [
        ({"source_path": "a.md", "normalized_path": "missing.md"}, "missing"),
        ({"source_path": "a.md", "normalized_path": "../outside.md"}, "path_escape_blocked"),
        ({"source_path": "a.md", "normalized_path": "source://a.md"}, "missing"),
    ]:
        hit, record = read_file_mirror(
            tmp_path,
            candidate,
            threshold=10,
            evidence_text_selector=_selector,
        )
        assert hit is None
        assert record is not None
        assert record["status"] == expected_status


def test_read_file_mirrors_preserves_order_and_records_parallel_errors(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")
    (tmp_path / "b.md").write_text("beta", encoding="utf-8")

    def selector(text: str):
        if text == "beta":
            raise RuntimeError("bad beta")
        return _selector(text)

    hits, records = read_file_mirrors(
        tmp_path,
        [
            {"source_path": "a.md", "normalized_path": "a.md", "confidence": 90},
            {"source_path": "b.md", "normalized_path": "b.md", "confidence": 80},
        ],
        threshold=70,
        evidence_text_selector=selector,
    )

    assert [hit.source_path for hit in hits] == ["a.md"]
    assert [record["source_path"] for record in records] == ["a.md", "b.md"]
    assert records[0]["status"] == "read"
    assert records[1]["status"] == "error"
    assert "bad beta" in records[1]["error"]


def test_read_file_mirrors_single_item_preserves_exception_behavior(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")

    with pytest.raises(RuntimeError, match="single failure"):
        read_file_mirrors(
            tmp_path,
            [{"source_path": "a.md", "normalized_path": "a.md", "confidence": 90}],
            threshold=70,
            evidence_text_selector=lambda _text: (_ for _ in ()).throw(RuntimeError("single failure")),
        )


def test_read_file_mirror_marks_truncated_tags(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("alpha", encoding="utf-8")

    hit, record = read_file_mirror(
        tmp_path,
        {"source_path": "a.md", "normalized_path": "a.md", "confidence": 65},
        threshold=50,
        evidence_text_selector=lambda text: (
            text[:2],
            {
                "strategy": "focused_excerpt",
                "truncated": True,
                "original_chars": len(text),
                "evidence_chars": 2,
                "selected_segments": [],
            },
        ),
    )

    assert hit is not None
    assert record is not None
    assert record["strategy"] == "focused_excerpt"
    assert "focused_excerpt" in hit.tags
    assert "mirror_truncated" in hit.tags


def test_read_file_mirror_uses_selector_span_metadata(tmp_path: Path) -> None:
    (tmp_path / "spec.pdf.md").write_text("# spec\n\n## Page 2\n\nneedle", encoding="utf-8")

    hit, record = read_file_mirror(
        tmp_path,
        {"source_path": "spec.pdf", "normalized_path": "spec.pdf.md", "confidence": 90},
        threshold=50,
        evidence_text_selector=lambda text: (
            text,
            {
                "strategy": "full_mirror",
                "truncated": False,
                "original_chars": len(text),
                "evidence_chars": len(text),
                "selected_segments": [],
                "span": "P2",
            },
        ),
    )

    assert hit is not None
    assert record is not None
    assert hit.span == "P2"
    assert record["span"] == "P2"
