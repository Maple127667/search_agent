from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
import hashlib

from ..retrieval import SearchHit


EvidenceTextSelector = Callable[[str], tuple[str, dict[str, Any]]]


def read_file_mirrors(
    root: Path,
    candidates: list[dict[str, Any]],
    *,
    threshold: int,
    evidence_text_selector: EvidenceTextSelector,
    max_workers: int = 6,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if not candidates:
        return [], []
    if len(candidates) <= 1:
        read_items = [
            read_file_mirror(
                root,
                candidates[0],
                threshold=threshold,
                evidence_text_selector=evidence_text_selector,
            )
        ]
    else:
        read_by_index: dict[int, tuple[SearchHit | None, dict[str, Any] | None]] = {}
        with ThreadPoolExecutor(max_workers=min(len(candidates), max_workers)) as executor:
            futures = {
                executor.submit(
                    read_file_mirror,
                    root,
                    candidate,
                    threshold=threshold,
                    evidence_text_selector=evidence_text_selector,
                ): index
                for index, candidate in enumerate(candidates)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    read_by_index[index] = future.result()
                except Exception as exc:
                    candidate = candidates[index]
                    read_by_index[index] = (
                        None,
                        {
                            "source_path": str(candidate.get("source_path") or ""),
                            "normalized_path": str(candidate.get("normalized_path") or ""),
                            "confidence": float(candidate.get("confidence") or 0),
                            "threshold": threshold,
                            "status": "error",
                            "error": str(exc)[:300],
                        },
                    )
        read_items = [read_by_index[index] for index in sorted(read_by_index)]
    hits: list[SearchHit] = []
    files: list[dict[str, Any]] = []
    for hit, file_record in read_items:
        if hit is not None:
            hits.append(hit)
        if file_record is not None:
            files.append(file_record)
    return hits, files


def read_file_mirror(
    root: Path,
    candidate: dict[str, Any],
    *,
    threshold: int,
    evidence_text_selector: EvidenceTextSelector,
) -> tuple[SearchHit | None, dict[str, Any] | None]:
    source_path = str(candidate.get("source_path") or "")
    normalized_path = str(candidate.get("normalized_path") or "")
    confidence = float(candidate.get("confidence") or 0)
    record: dict[str, Any] = {
        "source_path": source_path,
        "normalized_path": normalized_path,
        "confidence": round(confidence, 1),
        "threshold": threshold,
        "status": "missing",
        "reason": str(candidate.get("reason") or ""),
    }
    if not source_path or not normalized_path or normalized_path.startswith("source://"):
        return None, record
    mirror_path = (root / normalized_path).resolve()
    try:
        mirror_path.relative_to(root.resolve())
    except ValueError:
        record["status"] = "path_escape_blocked"
        return None, record
    if not mirror_path.is_file():
        return None, record
    text = mirror_path.read_text(encoding="utf-8", errors="replace")
    evidence_text, evidence_meta = evidence_text_selector(text)
    record["status"] = "read"
    record["size"] = len(text)
    record.update(evidence_meta)
    requested_by_llm = "llm requested" in record["reason"].casefold()
    tags = _dedupe_strings([*_string_list(candidate.get("tags")), "file_mirror", f"confidence:{int(confidence)}"], limit=24)
    if evidence_meta.get("truncated"):
        tags = _dedupe_strings([*tags, "focused_excerpt", "mirror_truncated"], limit=24)
    hit = SearchHit(
        chunk_id=f"file_mirror:{_stable_hash(source_path + ':' + normalized_path + ':' + str(evidence_meta.get('strategy')))}",
        source_path=source_path,
        normalized_path=normalized_path,
        span=str(evidence_meta.get("span") or "file_mirror"),
        text=evidence_text,
        summary=str(candidate.get("summary") or f"File mirror for {source_path}")[:260],
        tags=tags,
        evidence_type=str(candidate.get("evidence_type") or "generic"),
        score=(420 if requested_by_llm else 180) + confidence,
        reason="file_mirror",
        collector="read_file_mirrors",
        collector_score=confidence,
        collector_notes=(
            f"file confidence {confidence:.0f}/{threshold}; "
            f"{evidence_meta.get('strategy')}; "
            f"{record['reason']}"
        ),
    )
    return hit, record


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _dedupe_strings(values: list[str], *, limit: int) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = " ".join(str(value).split()).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result[:limit]


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


__all__ = ["read_file_mirror", "read_file_mirrors"]
