from pathlib import Path

from search_agent.agent_core.direct_retrieval import execute_direct_retrieval, file_candidates
from search_agent.normalizer import sync_tree
from search_agent.retrieval import SearchHit


def test_execute_direct_retrieval_search_returns_hits(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "imu.md").write_text("# IMU\n\nIMU calibration should check cable direction.\n", encoding="utf-8")
    sync_tree(source, normalized)

    result = execute_direct_retrieval(normalized, "search", {"query": "IMU calibration"}, "搜索 IMU calibration", default_limit=5)

    assert result is not None
    assert result.action == "search"
    assert result.query == "IMU calibration"
    assert result.result["count"] >= 1
    assert result.message.startswith("找到")
    assert any(hit["source_path"] == "imu.md" for hit in result.result["hits"])


def test_execute_direct_retrieval_send_file_returns_deduped_candidates(tmp_path: Path) -> None:
    source = tmp_path / "source"
    normalized = tmp_path / "normalized"
    source.mkdir()
    (source / "imu.md").write_text("# IMU\n\nIMU calibration summary.\n", encoding="utf-8")
    sync_tree(source, normalized)

    result = execute_direct_retrieval(normalized, "send_file", {"query": "IMU"}, "发送文件 IMU", default_limit=5)

    assert result is not None
    assert result.action == "send_file"
    assert result.result["files"][0]["source_path"] == "imu.md"
    assert result.message == "找到 1 个候选文件。"


def test_file_candidates_prefers_non_memory_and_dedupes() -> None:
    hits = [
        SearchHit(
            chunk_id="mem",
            source_path="_agent_workspace/memory/preferences/mem.md",
            normalized_path="_agent_workspace/memory/preferences/mem.md",
            span="L1",
            text="memory",
            summary="memory",
            tags=["memory"],
            evidence_type="memory",
            score=999,
            reason="test",
        ),
        SearchHit(
            chunk_id="doc1",
            source_path="imu.md",
            normalized_path="imu.md.md",
            span="L1",
            text="doc",
            summary="doc",
            tags=["doc"],
            evidence_type="doc",
            score=10,
            reason="test",
        ),
        SearchHit(
            chunk_id="doc2",
            source_path="imu.md",
            normalized_path="imu.md.md",
            span="L2",
            text="doc duplicate",
            summary="doc duplicate",
            tags=["doc"],
            evidence_type="doc",
            score=20,
            reason="test",
        ),
    ]

    files = file_candidates(hits)

    assert [item["source_path"] for item in files] == ["imu.md", "_agent_workspace/memory/preferences/mem.md"]
