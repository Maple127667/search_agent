from pathlib import Path
import sqlite3

from search_agent.agent_core.count_aggregation import aggregate_count, aggregate_week_count, looks_like_week_count_question, week_markers
from search_agent.retrieval import SearchHit


def _hit(source_path: str, text: str, *, span: str = "L1", score: float = 70, summary: str = "") -> SearchHit:
    return SearchHit(
        chunk_id=f"chunk:{source_path}:{span}",
        source_path=source_path,
        normalized_path=f"{source_path}.md",
        span=span,
        text=text,
        summary=summary,
        tags=["doc"],
        evidence_type="doc",
        score=score,
        reason="test",
    )


def _relevance(terms: list[str]):
    def score(text: str) -> float:
        folded = text.casefold()
        return float(sum(10 for term in terms if term and term.casefold() in folded))

    return score


def _write_count_index(root: Path) -> None:
    conn = sqlite3.connect(root / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT,
                source_path TEXT,
                normalized_path TEXT,
                span TEXT,
                text TEXT,
                summary TEXT,
                tags TEXT,
                evidence_type TEXT
            )
            """
        )
        rows = [
            ("c1", "alpha.md", "alpha.md.md", "L1", "Alpha report body", "Alpha summary", "doc alpha", "doc"),
            ("c2", "beta.md", "beta.md.md", "L1", "Beta report body", "Beta summary", "doc beta", "doc"),
        ]
        conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
        conn.commit()
    finally:
        conn.close()


def _build_index_noop(_root: Path) -> None:
    raise AssertionError("index should already exist")


def test_week_markers_extract_dates_specific_and_generic_weeks() -> None:
    markers = week_markers(
        "2026-04-17\n2026年第2周\n2026-W03\nWeek 4\nW04",
        source_path="weekly.md",
        span="L10-L14",
    )

    assert [item["label"] for item in markers] == ["2026-04-17", "2026-W02", "2026-W03", "第4周"]
    assert [item["line"] for item in markers] == [10, 11, 12, 13]


def test_aggregate_week_count_deduplicates_markers_and_scores_files() -> None:
    terms = ["周报"]
    candidates = [
        _hit("weekly.md", "## 2026年第1周\n内容\n## 2026-W02", score=80, summary="周报汇总"),
        _hit("weekly.md", "## 2026年第1周\n重复", span="L5", score=60, summary="周报重复"),
        _hit("other.md", "Week 3 notes", score=50, summary="weekly"),
    ]

    hits, result = aggregate_week_count(
        "我一共有几周的周报？",
        candidates,
        {"subject": "周报", "unit": "周"},
        subject="周报",
        terms=terms,
        limit=5,
        relevance_scorer=_relevance(terms),
    )

    assert result["mode"] == "count_distinct_week_marker"
    assert result["count"] == 3
    assert [item["label"] for item in result["items"]] == ["第3周", "2026-W01", "2026-W02"]
    assert [hit.source_path for hit in hits] == ["weekly.md", "other.md"]
    assert hits[0].reason == "aggregate_evidence:aggregate_week_count"


def test_aggregate_count_counts_distinct_relevant_sources(tmp_path: Path) -> None:
    _write_count_index(tmp_path)
    terms = ["Alpha", "report"]
    existing = [
        _hit("alpha.md", "Alpha report body", score=30, summary="Alpha summary"),
        _hit("alpha.md", "Alpha report second chunk", span="L2", score=90, summary="Alpha second"),
        _hit("noise.md", "nothing useful", score=99),
    ]

    hits, result = aggregate_count(
        tmp_path,
        "How many Alpha report files?",
        existing,
        {"subject": "Alpha report", "unit": "files"},
        subject="Alpha report",
        terms=terms,
        limit=10,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
        relevance_scorer=_relevance(terms),
    )

    assert result["mode"] == "count_distinct_source_path"
    assert result["count"] == 2
    assert [item["source_path"] for item in result["files"]] == ["alpha.md", "beta.md"]
    assert hits[0].source_path == "alpha.md"
    assert hits[0].score == 100


def test_aggregate_count_week_falls_back_to_all_chunks_when_initial_candidates_empty(tmp_path: Path) -> None:
    conn = sqlite3.connect(tmp_path / "index.sqlite")
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
                chunk_id TEXT,
                source_path TEXT,
                normalized_path TEXT,
                span TEXT,
                text TEXT,
                summary TEXT,
                tags TEXT,
                evidence_type TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("c1", "weekly.md", "weekly.md.md", "L1-L3", "## 2026年第1周\n## Week 2", "周报", "doc", "doc"),
        )
        conn.commit()
    finally:
        conn.close()

    hits, result = aggregate_count(
        tmp_path,
        "我一共有几周的周报？",
        [],
        {"subject": "周报", "unit": "周"},
        subject="周报",
        terms=["NoTermMatch"],
        limit=5,
        index_filename="index.sqlite",
        build_index_fn=_build_index_noop,
        relevance_scorer=_relevance(["NoTermMatch"]),
    )

    assert result["mode"] == "count_distinct_week_marker"
    assert result["count"] == 2
    assert [hit.source_path for hit in hits] == ["weekly.md"]


def test_looks_like_week_count_question_uses_question_subject_or_unit() -> None:
    assert looks_like_week_count_question("我一共有几周的周报？", {})
    assert looks_like_week_count_question("how many reports?", {"unit": "week"})
    assert not looks_like_week_count_question("how many files?", {"unit": "file"})
