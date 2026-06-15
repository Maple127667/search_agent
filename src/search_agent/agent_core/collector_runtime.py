from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from pathlib import Path
from typing import Any, Callable
import time

from ..retrieval import SearchHit


RetrieveFn = Callable[[Path, str, int], list[SearchHit]]
ScoreHitsFn = Callable[[str, list[SearchHit], str], list[SearchHit]]
GateHitsFn = Callable[[list[SearchHit], str], tuple[list[SearchHit], dict[str, Any]]]
HitsResultFn = Callable[[list[SearchHit]], dict[str, Any]]


def elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def collector_batch_result(collector: str, started: float, **values: Any) -> dict[str, Any]:
    return {"collector": collector, "elapsed_ms": elapsed_ms(started), **values}


def parallel_retrieve_queries(
    root: Path,
    queries: list[str],
    *,
    limit: int,
    retrieve_fn: RetrieveFn,
    score_hits: ScoreHitsFn,
    gate_hits_by_file: GateHitsFn,
    hits_result: HitsResultFn,
    timeout_seconds: int,
    max_workers: int = 6,
) -> list[dict[str, Any]]:
    if not queries:
        return []
    workers = min(len(queries), max_workers)
    if workers <= 1:
        return [
            _retrieve_query_result(
                root,
                queries[0],
                limit=limit,
                parallel=False,
                retrieve_fn=retrieve_fn,
                score_hits=score_hits,
                gate_hits_by_file=gate_hits_by_file,
                hits_result=hits_result,
            )
        ]

    results: dict[int, dict[str, Any]] = {}
    executor = ThreadPoolExecutor(max_workers=workers)
    futures = {executor.submit(_timed_retrieve, root, query, limit, retrieve_fn): (index, query) for index, query in enumerate(queries)}
    try:
        try:
            completed = as_completed(futures, timeout=timeout_seconds)
            for future in completed:
                index, query = futures[future]
                results[index] = _retrieve_future_result(
                    future,
                    query=query,
                    limit=limit,
                    parallel=True,
                    score_hits=score_hits,
                    gate_hits_by_file=gate_hits_by_file,
                    hits_result=hits_result,
                )
        except FuturesTimeoutError:
            pass
        for future, (index, query) in futures.items():
            if index in results:
                continue
            future.cancel()
            results[index] = timed_out_retrieve_result(query=query, limit=limit, timeout_seconds=timeout_seconds)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return [results[index] for index in sorted(results)]


def timed_out_retrieve_result(*, query: str, limit: int, timeout_seconds: int) -> dict[str, Any]:
    file_gate = {"searched_files": [], "accepted_files": [], "rejected_files": []}
    return {
        "query": query,
        "limit": limit,
        "parallel": True,
        "hits": [],
        "raw_hits": [],
        "file_gate": file_gate,
        "result": {
            "count": 0,
            "evidence": [],
            "elapsed_ms": timeout_seconds * 1000,
            "error": "retrieve_timeout",
            "timeout_seconds": timeout_seconds,
        },
    }


def run_parallel_read_collectors(
    source_grep_task: Callable[[], tuple[list[SearchHit], dict[str, Any]]],
    mentioned_files_task: Callable[[], tuple[list[SearchHit], dict[str, Any]]],
    *,
    timeout_seconds: int,
) -> tuple[list[SearchHit], dict[str, Any], list[SearchHit], dict[str, Any], dict[str, Any]]:
    executor = ThreadPoolExecutor(max_workers=2)
    source_future = executor.submit(source_grep_task)
    mentioned_future = executor.submit(mentioned_files_task)
    try:
        try:
            source_hits, source_result = source_future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            source_future.cancel()
            source_hits = []
            source_result = {
                "count": 0,
                "evidence": [],
                "elapsed_ms": timeout_seconds * 1000,
                "error": "source_grep_timeout",
                "timeout_seconds": timeout_seconds,
            }
        except Exception as exc:
            source_hits = []
            source_result = {"count": 0, "evidence": [], "elapsed_ms": 0, "error": str(exc)[:500]}
        try:
            mentioned_hits, mentioned_result = mentioned_future.result(timeout=timeout_seconds)
        except FuturesTimeoutError:
            mentioned_future.cancel()
            mentioned_hits = []
            mentioned_result = {
                "count": 0,
                "elapsed_ms": timeout_seconds * 1000,
                "error": "read_mentioned_files_timeout",
                "timeout_seconds": timeout_seconds,
            }
        except Exception as exc:
            mentioned_hits = []
            mentioned_result = {"count": 0, "elapsed_ms": 0, "error": str(exc)[:500]}
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    return source_hits, source_result, mentioned_hits, mentioned_result, {
        "collector": "parallel_read_collectors",
        "parallel": True,
        "worker_count": 2,
        "hit_count": len(source_hits) + len(mentioned_hits),
    }


def _retrieve_query_result(
    root: Path,
    query: str,
    *,
    limit: int,
    parallel: bool,
    retrieve_fn: RetrieveFn,
    score_hits: ScoreHitsFn,
    gate_hits_by_file: GateHitsFn,
    hits_result: HitsResultFn,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        raw_hits = retrieve_fn(root, query, limit)
        elapsed = elapsed_ms(started)
        return _build_retrieve_result(
            raw_hits,
            elapsed,
            query=query,
            limit=limit,
            parallel=parallel,
            score_hits=score_hits,
            gate_hits_by_file=gate_hits_by_file,
            hits_result=hits_result,
        )
    except Exception as exc:
        file_gate = {"searched_files": [], "accepted_files": [], "rejected_files": []}
        return {
            "query": query,
            "limit": limit,
            "parallel": parallel,
            "hits": [],
            "raw_hits": [],
            "file_gate": file_gate,
            "result": {"count": 0, "evidence": [], "elapsed_ms": elapsed_ms(started), "error": str(exc)[:500]},
        }


def _timed_retrieve(root: Path, query: str, limit: int, retrieve_fn: RetrieveFn) -> tuple[list[SearchHit], int]:
    started = time.perf_counter()
    return retrieve_fn(root, query, limit), elapsed_ms(started)


def _retrieve_future_result(
    future: Any,
    *,
    query: str,
    limit: int,
    parallel: bool,
    score_hits: ScoreHitsFn,
    gate_hits_by_file: GateHitsFn,
    hits_result: HitsResultFn,
) -> dict[str, Any]:
    try:
        raw_hits, elapsed = future.result(timeout=0)
        return _build_retrieve_result(
            raw_hits,
            elapsed,
            query=query,
            limit=limit,
            parallel=parallel,
            score_hits=score_hits,
            gate_hits_by_file=gate_hits_by_file,
            hits_result=hits_result,
        )
    except Exception as exc:
        file_gate = {"searched_files": [], "accepted_files": [], "rejected_files": []}
        return {
            "query": query,
            "limit": limit,
            "parallel": parallel,
            "hits": [],
            "raw_hits": [],
            "file_gate": file_gate,
            "result": {"count": 0, "evidence": [], "elapsed_ms": 0, "error": str(exc)[:500]},
        }


def _build_retrieve_result(
    raw_hits: list[SearchHit],
    elapsed: int,
    *,
    query: str,
    limit: int,
    parallel: bool,
    score_hits: ScoreHitsFn,
    gate_hits_by_file: GateHitsFn,
    hits_result: HitsResultFn,
) -> dict[str, Any]:
    hits = score_hits(query, raw_hits, "retrieve")
    accepted_hits, file_gate = gate_hits_by_file(hits, query)
    result = hits_result(hits)
    result["elapsed_ms"] = elapsed
    result["searched_files"] = file_gate["searched_files"]
    result["accepted_files"] = file_gate["accepted_files"]
    result["rejected_files"] = file_gate["rejected_files"]
    return {
        "query": query,
        "limit": limit,
        "parallel": parallel,
        "hits": accepted_hits,
        "raw_hits": hits,
        "file_gate": file_gate,
        "result": result,
    }


__all__ = [
    "collector_batch_result",
    "elapsed_ms",
    "parallel_retrieve_queries",
    "run_parallel_read_collectors",
    "timed_out_retrieve_result",
]
