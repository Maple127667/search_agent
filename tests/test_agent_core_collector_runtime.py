from pathlib import Path
import time

from search_agent.agent_core.collector_runtime import (
    collector_batch_result,
    elapsed_ms,
    parallel_retrieve_queries,
    run_parallel_read_collectors,
    timed_out_retrieve_result,
)
from search_agent.retrieval import SearchHit


def _hit(query: str, *, source_path: str | None = None) -> SearchHit:
    source = source_path or f"{query}.md"
    return SearchHit(
        chunk_id=f"{query}:1",
        source_path=source,
        normalized_path=f"{source}.md",
        span="L1",
        text=f"{query} evidence",
        summary=f"{query} summary",
        tags=[],
        evidence_type="doc",
        score=1,
        reason="test",
    )


def test_parallel_retrieve_queries_preserves_order_and_gates_hits(tmp_path: Path) -> None:
    def retrieve_fn(_root: Path, query: str, limit: int) -> list[SearchHit]:
        assert limit == 3
        return [_hit(query)]

    def score_hits(query: str, hits: list[SearchHit], collector: str) -> list[SearchHit]:
        assert collector == "retrieve"
        return [
            SearchHit(
                chunk_id=hit.chunk_id,
                source_path=hit.source_path,
                normalized_path=hit.normalized_path,
                span=hit.span,
                text=hit.text,
                summary=hit.summary,
                tags=hit.tags,
                evidence_type=hit.evidence_type,
                score=99,
                reason=f"scored:{query}",
            )
            for hit in hits
        ]

    def gate_hits(hits: list[SearchHit], query: str):
        return hits[:1], {
            "searched_files": [{"source_path": hits[0].source_path, "query": query}],
            "accepted_files": [{"source_path": hits[0].source_path}],
            "rejected_files": [],
        }

    results = parallel_retrieve_queries(
        tmp_path,
        ["alpha", "beta"],
        limit=3,
        retrieve_fn=retrieve_fn,
        score_hits=score_hits,
        gate_hits_by_file=gate_hits,
        hits_result=lambda hits: {"count": len(hits), "evidence": [{"source_path": hit.source_path} for hit in hits]},
        timeout_seconds=5,
    )

    assert [item["query"] for item in results] == ["alpha", "beta"]
    assert all(item["parallel"] is True for item in results)
    assert results[0]["hits"][0].reason == "scored:alpha"
    assert results[1]["result"]["accepted_files"] == [{"source_path": "beta.md"}]


def test_parallel_retrieve_queries_single_worker_and_error_result(tmp_path: Path) -> None:
    def bad_retrieve(_root: Path, _query: str, _limit: int) -> list[SearchHit]:
        raise RuntimeError("boom")

    result = parallel_retrieve_queries(
        tmp_path,
        ["alpha"],
        limit=2,
        retrieve_fn=bad_retrieve,
        score_hits=lambda _query, hits, _collector: hits,
        gate_hits_by_file=lambda hits, _query: (hits, {"searched_files": [], "accepted_files": [], "rejected_files": []}),
        hits_result=lambda hits: {"count": len(hits), "evidence": []},
        timeout_seconds=5,
    )[0]

    assert result["parallel"] is False
    assert result["hits"] == []
    assert "boom" in result["result"]["error"]


def test_timeout_and_collector_batch_helpers() -> None:
    timeout = timed_out_retrieve_result(query="slow", limit=4, timeout_seconds=7)
    started = time.perf_counter()
    batch = collector_batch_result("retrieve", started, hit_count=2)

    assert timeout["result"]["elapsed_ms"] == 7000
    assert timeout["result"]["error"] == "retrieve_timeout"
    assert batch["collector"] == "retrieve"
    assert batch["hit_count"] == 2
    assert elapsed_ms(started) >= 0


def test_run_parallel_read_collectors_collects_results_and_handles_errors() -> None:
    source_hits, source_result, mentioned_hits, mentioned_result, batch = run_parallel_read_collectors(
        lambda: ([_hit("source")], {"count": 1, "elapsed_ms": 3}),
        lambda: ([_hit("mentioned")], {"count": 1, "elapsed_ms": 4}),
        timeout_seconds=5,
    )

    assert [hit.source_path for hit in source_hits + mentioned_hits] == ["source.md", "mentioned.md"]
    assert source_result["elapsed_ms"] == 3
    assert mentioned_result["elapsed_ms"] == 4
    assert batch["hit_count"] == 2

    _source_hits, source_error, mentioned_hits, mentioned_result, batch = run_parallel_read_collectors(
        lambda: (_ for _ in ()).throw(RuntimeError("source failed")),
        lambda: ([_hit("ok")], {"count": 1, "elapsed_ms": 1}),
        timeout_seconds=5,
    )

    assert source_error["error"] == "source failed"
    assert mentioned_hits[0].source_path == "ok.md"
    assert mentioned_result["count"] == 1
    assert batch["hit_count"] == 1
