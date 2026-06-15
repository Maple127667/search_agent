from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..retrieval import SearchHit, retrieve


DIRECT_RETRIEVAL_ACTIONS = {"search", "send_file"}


@dataclass(frozen=True, slots=True)
class DirectRetrievalExecution:
    action: str
    query: str
    limit: int
    hits: list[SearchHit]
    result: dict[str, Any]
    message: str


def execute_direct_retrieval(
    normalized_root: str | Path,
    action: str,
    args: dict[str, Any],
    message: str,
    *,
    default_limit: int,
) -> DirectRetrievalExecution | None:
    if action not in DIRECT_RETRIEVAL_ACTIONS:
        return None
    root = Path(normalized_root).resolve()
    query = str(args.get("query") or message)
    limit = int(args.get("limit") or default_limit)
    hits = retrieve(root, query, limit=limit)
    result: dict[str, Any] = {"hits": [asdict(hit) for hit in hits], "count": len(hits)}
    if action == "send_file":
        result["files"] = file_candidates(hits)
    response_message = (
        f"找到 {len(hits)} 条相关证据。"
        if action == "search"
        else f"找到 {len(result['files'])} 个候选文件。"
    )
    return DirectRetrievalExecution(
        action=action,
        query=query,
        limit=limit,
        hits=hits,
        result=result,
        message=response_message,
    )


def file_candidates(hits: list[SearchHit]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    files: list[dict[str, Any]] = []
    sorted_hits = sorted(hits, key=lambda item: (str(item.source_path).startswith("_agent_workspace/memory/"), -item.score))
    for hit in sorted_hits:
        key = (hit.source_path, hit.normalized_path)
        if key in seen:
            continue
        seen.add(key)
        files.append(
            {
                "source_path": hit.source_path,
                "normalized_path": hit.normalized_path,
                "evidence_type": hit.evidence_type,
                "summary": hit.summary,
                "score": hit.score,
                "tags": hit.tags,
            }
        )
    return files


__all__ = ["DIRECT_RETRIEVAL_ACTIONS", "DirectRetrievalExecution", "execute_direct_retrieval", "file_candidates"]
