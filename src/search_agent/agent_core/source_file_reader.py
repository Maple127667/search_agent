from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import hashlib

from ..retrieval import SearchHit
from .source_grep import source_grep_file_allowed, source_newer_than_index, source_path_evidence_type


CleanPathFn = Callable[[str], str]
EvidenceTextSelector = Callable[[str], tuple[str, dict[str, Any]]]


def read_source_files(
    normalized_root: Path,
    source_root: Path | None,
    paths: list[str],
    *,
    reason: str,
    clean_path_fn: CleanPathFn,
    evidence_text_selector: EvidenceTextSelector,
    max_paths: int = 8,
) -> tuple[list[SearchHit], list[dict[str, Any]]]:
    if source_root is None or not source_root.exists():
        return [], [{"status": "skipped", "reason": "no source_root", "requested_paths": paths[:20]}]
    hits: list[SearchHit] = []
    records: list[dict[str, Any]] = []
    for requested in paths[:max_paths]:
        clean = clean_path_fn(requested)
        if not clean:
            continue
        source_file = resolve_source_file(source_root, clean)
        if source_file is None:
            records.append({"requested_path": clean, "status": "missing"})
            continue
        if not source_grep_file_allowed(source_root, source_file):
            records.append({"requested_path": clean, "status": "not_allowed"})
            continue
        try:
            text = read_source_text(source_file)
        except OSError as exc:
            records.append({"requested_path": clean, "status": "error", "error": str(exc)[:300]})
            continue
        relative_path = source_file.relative_to(source_root).as_posix()
        evidence_text, evidence_meta = evidence_text_selector(text)
        tags = ["live_source", "direct_source_read"]
        if evidence_meta.get("truncated"):
            tags.extend(["focused_excerpt", "source_truncated"])
        if source_newer_than_index(normalized_root, source_file, relative_path):
            tags.append("source_newer_than_index")
        hit = SearchHit(
            chunk_id=f"source_file:{_stable_hash(relative_path + ':' + str(evidence_meta.get('strategy')) + ':' + evidence_text[:2000])}",
            source_path=relative_path,
            normalized_path=f"source://{relative_path}",
            span="source_file",
            text=evidence_text,
            summary=f"Direct source file read: {relative_path}",
            tags=tags,
            evidence_type=source_path_evidence_type(relative_path),
            score=460,
            reason=f"llm_requested_source_file:{reason}".strip(":"),
            collector="read_source_files",
            collector_score=100,
            collector_notes="agent requested direct source file read",
        )
        hits.append(hit)
        records.append(
            {
                "requested_path": clean,
                "source_path": relative_path,
                "status": "read",
                "size": len(text),
                **evidence_meta,
                "evidence_type": hit.evidence_type,
            }
        )
    return hits, records


def resolve_source_file(source_root: Path, requested_path: str) -> Path | None:
    normalized = requested_path.replace("\\", "/").strip().strip("/").casefold()
    if not normalized or ".." in Path(normalized).parts:
        return None
    direct = (source_root / normalized).resolve()
    try:
        direct.relative_to(source_root.resolve())
    except ValueError:
        return None
    if direct.is_file():
        return direct
    basename = Path(normalized).name
    matches = [
        path
        for path in sorted(source_root.rglob(basename))
        if path.is_file() and path.name.casefold() == basename
    ]
    return matches[0].resolve() if matches else None


def read_source_text(path: Path) -> str:
    raw = path.read_bytes()
    sample = raw[:4096]
    if sample.startswith(b"\xff\xfe"):
        encoding = "utf-16le"
    elif sample.startswith(b"\xfe\xff"):
        encoding = "utf-16be"
    elif sample.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif sample[1:2] == b"\x00" or sample[3:4] == b"\x00":
        encoding = "utf-16le"
    else:
        encoding = "utf-8"
    return raw.decode(encoding, errors="replace").replace("\r\n", "\n")


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


__all__ = ["read_source_files", "read_source_text", "resolve_source_file"]
