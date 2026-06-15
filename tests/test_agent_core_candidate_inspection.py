from pathlib import Path

import pytest

from search_agent.agent_core.candidate_inspection import (
    inspect_candidate_file,
    inspect_candidate_files,
    relevant_file_chunks,
    render_inspection_evidence,
    symbol_preview,
)


def _inspect_data(source_path: str = "manual.docx") -> dict:
    return {
        "manifest": {
            "source_path": source_path,
            "normalized_path": f"normalized/{source_path}.md",
            "file_type": "docx",
            "status": "ok",
            "summary": "Manual summary with InspectNeedle.",
        },
        "attributes": {
            "tags": ["docx", "metadata", "table", "docx"],
            "chunks": [
                {
                    "span": "L1-L2",
                    "summary": "General introduction",
                    "text": "General manual text.",
                    "evidence_type": "doc",
                },
                {
                    "span": "L8-L10",
                    "summary": "InspectNeedle table",
                    "text": "InspectNeedle lubrication is weekly.",
                    "evidence_type": "doc",
                },
            ],
            "symbol_details": [{"name": "LubricationTable", "kind": "table", "line": 8}],
            "config_keys": ["frequency"],
            "imports": ["word/header1.xml"],
            "segments": [{"start": 0}],
        },
    }


def _scorer(text: str) -> float:
    score = 0.0
    if "InspectNeedle" in text:
        score += 40
    if "manual.docx" in text:
        score += 5
    return score


def test_inspect_candidate_file_builds_structured_hit_and_relevant_chunk(tmp_path: Path) -> None:
    def inspect_path(_root: Path, source_path: str) -> dict:
        return _inspect_data(source_path)

    hits, inspection = inspect_candidate_file(
        tmp_path,
        {"source_path": "manual.docx", "normalized_path": "normalized/manual.docx.md", "evidence_type": "doc"},
        terms=["InspectNeedle"],
        wants_structure=True,
        inspect_path_fn=inspect_path,
        relevance_scorer=_scorer,
        path_mentioned_fn=lambda source_path: source_path == "manual.docx",
    )

    assert inspection is not None
    assert inspection["source_path"] == "manual.docx"
    assert inspection["tags"] == ["docx", "metadata", "table", "docx"]
    assert inspection["chunk_count"] == 2
    assert inspection["segment_count"] == 1
    assert inspection["symbols"] == [{"name": "LubricationTable", "kind": "table", "line": 8}]
    assert "InspectNeedle lubrication is weekly." in inspection["relevant_text"]

    assert [hit.span for hit in hits] == ["inspect", "L8-L10"]
    assert hits[0].reason == "inspect_candidate_files"
    assert hits[0].source_path == "manual.docx"
    assert hits[0].score == 345
    assert hits[1].text == "InspectNeedle lubrication is weekly."
    assert hits[1].tags == ["docx", "metadata", "table", "inspect", "candidate_chunk"]


def test_inspect_candidate_file_skips_missing_or_incomplete_data(tmp_path: Path) -> None:
    def missing(_root: Path, _source_path: str) -> dict:
        raise FileNotFoundError("missing")

    assert inspect_candidate_file(
        tmp_path,
        {"source_path": "missing.md"},
        terms=[],
        wants_structure=False,
        inspect_path_fn=missing,
        relevance_scorer=lambda _text: 0,
        path_mentioned_fn=lambda _source_path: False,
    ) == ([], None)

    assert inspect_candidate_file(
        tmp_path,
        {"source_path": "empty.md"},
        terms=[],
        wants_structure=False,
        inspect_path_fn=lambda _root, _source_path: {"manifest": {}, "attributes": {}},
        relevance_scorer=lambda _text: 0,
        path_mentioned_fn=lambda _source_path: False,
    ) == ([], None)


def test_inspect_candidate_files_preserves_parallel_order_and_swallows_item_errors(tmp_path: Path) -> None:
    def inspect_path(_root: Path, source_path: str) -> dict:
        if source_path == "bad.md":
            raise RuntimeError("bad file")
        return _inspect_data(source_path)

    hits, inspections = inspect_candidate_files(
        tmp_path,
        [
            {"source_path": "a.md", "normalized_path": "a.md", "evidence_type": "doc"},
            {"source_path": "bad.md", "normalized_path": "bad.md", "evidence_type": "doc"},
            {"source_path": "c.md", "normalized_path": "c.md", "evidence_type": "doc"},
        ],
        terms=["InspectNeedle"],
        wants_structure=False,
        inspect_path_fn=inspect_path,
        relevance_scorer=_scorer,
        path_mentioned_fn=lambda _source_path: False,
        limit=3,
    )

    assert [inspection["source_path"] for inspection in inspections] == ["a.md", "c.md"]
    assert [hit.source_path for hit in hits if hit.span == "inspect"] == ["a.md", "c.md"]


def test_single_candidate_inspection_preserves_unexpected_exception(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="single failure"):
        inspect_candidate_files(
            tmp_path,
            [{"source_path": "bad.md"}],
            terms=[],
            wants_structure=False,
            inspect_path_fn=lambda _root, _source_path: (_ for _ in ()).throw(RuntimeError("single failure")),
            relevance_scorer=lambda _text: 0,
            path_mentioned_fn=lambda _source_path: False,
            limit=1,
        )


def test_helpers_render_symbols_and_relevant_chunks() -> None:
    assert symbol_preview([{"name": "Alpha", "kind": "class", "line": "3"}, {"kind": "function"}], limit=4) == [
        {"name": "Alpha", "kind": "class", "line": 3}
    ]

    chunks = [
        {"summary": "low", "text": "nothing"},
        {"summary": "high", "text": "Needle"},
    ]
    assert relevant_file_chunks(chunks, lambda text: 10 if "Needle" in text else 0, limit=1) == [chunks[1]]

    text = render_inspection_evidence(
        {
            "source_path": "a.md",
            "file_type": "markdown",
            "status": "ok",
            "summary": "summary",
            "tags": ["doc"],
            "chunk_count": 1,
            "symbols": [{"name": "Alpha", "kind": "class", "line": 3}],
            "chunks": [{"span": "L1", "evidence_type": "doc", "summary": "chunk"}],
            "relevant_text": "Needle detail",
        }
    )
    assert "Structured inspection for a.md" in text
    assert "Symbols: class:Alpha@3" in text
    assert "Relevant text:\nNeedle detail" in text
