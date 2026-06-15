from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import hashlib
import json
import re
import time

from ..retrieval import SearchHit
from .read_only_validation import is_private_runtime_file


EvidencePreviewFn = Callable[[SearchHit], dict[str, Any]]


SOURCE_GREP_EXTENSIONS = {
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".css",
    ".csv",
    ".env",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".jsx",
    ".log",
    ".lua",
    ".md",
    ".py",
    ".rs",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}


def source_grep_evidence(
    normalized_root: Path,
    source_root: Path | None,
    *,
    terms: list[str],
    path_filters: list[str],
    should_scan: bool,
    limit: int,
    time_budget_seconds: int,
    file_budget: int,
    evidence_preview: EvidencePreviewFn,
    index_filename: str = "index.sqlite",
) -> tuple[list[SearchHit], dict[str, Any]]:
    if source_root is None or not source_root.exists():
        return [], {"count": 0, "terms": [], "policy": "skipped: no source_root"}
    if not terms:
        return [], {"count": 0, "terms": [], "policy": "skipped: no searchable terms"}
    if not should_scan:
        return [], {
            "count": 0,
            "terms": terms,
            "path_filters": path_filters,
            "policy": "skipped: source is synced and question does not require live source scan",
        }

    started = time.perf_counter()
    hits: list[SearchHit] = []
    scanned_files = 0
    timed_out = False
    file_budget_reached = False
    for path in sorted(source_root.rglob("*")):
        if len(hits) >= limit:
            break
        if scanned_files >= file_budget:
            file_budget_reached = True
            break
        if time.perf_counter() - started > time_budget_seconds:
            timed_out = True
            break
        if not source_grep_file_allowed(source_root, path, index_filename=index_filename):
            continue
        relative_path = path.relative_to(source_root).as_posix()
        if path_filters and not source_grep_path_matches(relative_path, path_filters):
            continue
        scanned_files += 1
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        folded_lines = [line.casefold() for line in text.splitlines()]
        lines = text.splitlines()
        for line_index, folded_line in enumerate(folded_lines, start=1):
            matched_terms = [term for term in terms if term.casefold() in folded_line]
            if not matched_terms:
                continue
            start_line = max(1, line_index - 1)
            end_line = min(len(lines), line_index + 1)
            snippet = "\n".join(lines[start_line - 1 : end_line]).strip()
            evidence_type = source_path_evidence_type(relative_path)
            live_tags = ["source_grep", "live_source", *matched_terms[:6]]
            if source_newer_than_index(normalized_root, path, relative_path):
                live_tags.append("source_newer_than_index")
            hits.append(
                SearchHit(
                    chunk_id=source_grep_chunk_id(relative_path, start_line, end_line, snippet),
                    source_path=relative_path,
                    normalized_path=f"source://{relative_path}",
                    span=f"L{start_line}" if start_line == end_line else f"L{start_line}-L{end_line}",
                    text=snippet,
                    summary=f"Live source match for {', '.join(matched_terms[:3])}",
                    tags=live_tags,
                    evidence_type=evidence_type,
                    score=175 + len(matched_terms) * 12,
                    reason="source_grep",
                )
            )
            if len(hits) >= limit:
                break
    return hits, {
        "count": len(hits),
        "terms": terms,
        "path_filters": path_filters,
        "scanned_files": scanned_files,
        "timed_out": timed_out,
        "file_budget_reached": file_budget_reached,
        "time_budget_seconds": time_budget_seconds,
        "file_budget": file_budget,
        "evidence": [evidence_preview(hit) for hit in hits[:10]],
        "policy": "Read-only scan of current source_root text files; results are transient and are not written to normalized/index.sqlite.",
    }


def source_grep_path_filters(question: str) -> list[str]:
    return _dedupe_strings([item.replace("\\", "/") for item in re.findall(r"[\w./\\-]+\.[A-Za-z0-9]{1,8}", question)], limit=8)


def source_grep_path_matches(relative_path: str, filters: list[str]) -> bool:
    folded = relative_path.casefold()
    basename = Path(relative_path).name.casefold()
    for item in filters:
        clean = item.strip("/").casefold()
        if not clean:
            continue
        if clean == folded or clean == basename or folded.endswith("/" + clean):
            return True
    return False


def should_run_source_grep_after_retrieve(
    *,
    source_root_available: bool,
    has_path_filters: bool,
    wants_code_snippet: bool,
    wants_reference_location: bool,
    wants_concrete_value: bool,
    coverage_mode: str,
    indexed_hit_count: int,
    focus_terms: list[str],
    indexed_hits_cover_focus: bool,
) -> bool:
    if not source_root_available:
        return False
    if has_path_filters:
        return True
    if wants_code_snippet or wants_reference_location or wants_concrete_value:
        return True
    if str(coverage_mode or "").casefold() in {"comparison"}:
        return True
    if indexed_hit_count <= 0:
        return True
    if focus_terms and indexed_hits_cover_focus:
        return False
    return False


def should_scan_source_grep(
    *,
    path_filters: list[str],
    wants_code_snippet: bool,
    wants_reference_location: bool,
    wants_concrete_value: bool,
    coverage_mode: str,
) -> bool:
    if path_filters:
        return True
    if wants_code_snippet or wants_reference_location or wants_concrete_value:
        return True
    if str(coverage_mode or "").casefold() in {"comparison"}:
        return True
    return False


def source_root_has_unindexed_or_newer_files(
    normalized_root: Path,
    source_root: Path,
    *,
    time_budget_seconds: int,
    file_budget: int,
    index_filename: str = "index.sqlite",
) -> bool:
    started = time.perf_counter()
    checked = 0
    for path in sorted(source_root.rglob("*")):
        if checked >= file_budget or time.perf_counter() - started > time_budget_seconds:
            return True
        if not source_grep_file_allowed(source_root, path, index_filename=index_filename):
            continue
        checked += 1
        relative_path = path.relative_to(source_root).as_posix()
        if source_newer_than_index(normalized_root, path, relative_path):
            return True
    return False


def source_grep_file_allowed(root: Path, path: Path, *, index_filename: str = "index.sqlite") -> bool:
    if not path.is_file() or is_private_runtime_file(path, index_filename=index_filename):
        return False
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    if any(part.startswith(".") and part not in {".env"} for part in relative.parts):
        return False
    if path.suffix.casefold() not in SOURCE_GREP_EXTENSIONS:
        return False
    try:
        return path.stat().st_size <= 2_000_000
    except OSError:
        return False


def source_newer_than_index(normalized_root: Path, source_path: Path, relative_path: str) -> bool:
    manifest_path = normalized_root / f"{relative_path}.manifest.json"
    if not manifest_path.exists():
        return True
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        indexed_mtime = int(manifest.get("mtime_ns") or 0)
        return source_path.stat().st_mtime_ns > indexed_mtime
    except Exception:
        return False


def source_path_evidence_type(source_path: str) -> str:
    folded = source_path.replace("\\", "/").casefold()
    suffix = Path(folded).suffix
    if suffix in {".py", ".js", ".jsx", ".ts", ".tsx", ".c", ".cc", ".cpp", ".h", ".hpp", ".rs", ".lua"}:
        if "/test" in folded or "test_" in Path(folded).name or Path(folded).name.endswith("_test.py"):
            return "test"
        return "runtime_code"
    if suffix in {".yaml", ".yml", ".json", ".toml", ".ini", ".cfg", ".conf", ".env", ".xml"}:
        return "config"
    if suffix in {".csv", ".tsv"}:
        return "data"
    if suffix in {".md", ".txt", ".html", ".log"}:
        return "doc"
    return "generic"


def source_grep_chunk_id(source_path: str, start_line: int, end_line: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_path}:{start_line}:{end_line}:{text}".encode("utf-8")).hexdigest()[:16]
    return f"src_{digest}"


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


__all__ = [
    "SOURCE_GREP_EXTENSIONS",
    "source_grep_chunk_id",
    "source_grep_evidence",
    "source_grep_file_allowed",
    "source_grep_path_filters",
    "source_grep_path_matches",
    "source_newer_than_index",
    "source_path_evidence_type",
    "source_root_has_unindexed_or_newer_files",
    "should_run_source_grep_after_retrieve",
    "should_scan_source_grep",
]
