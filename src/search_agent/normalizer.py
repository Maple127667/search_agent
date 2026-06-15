from __future__ import annotations

import csv
import configparser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path
import hashlib
import json
import os
import posixpath
import re
import shutil
import sqlite3
import struct
import subprocess
import tarfile
import tempfile
import tomllib
from typing import Any
import zipfile
from xml.etree import ElementTree

from .llm import ChatClient, image_content_part
from .models import NORMALIZATION_VERSION, Attributes, Chunk, EvidenceType, FileStatus, Manifest, stable_id, utc_now, write_json


TEXT_EXTENSIONS = {
    ".c",
    ".cc",
    ".cfg",
    ".conf",
    ".cpp",
    ".csv",
    ".h",
    ".hpp",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".jsonl",
    ".jsx",
    ".log",
    ".lua",
    ".markdown",
    ".md",
    ".py",
    ".rs",
    ".sh",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
MARKDOWN_EXTENSIONS = {".md", ".markdown"}
HTML_EXTENSIONS = {".html", ".htm"}
CODE_EXTENSIONS = {".c", ".cc", ".cpp", ".h", ".hpp", ".js", ".jsx", ".lua", ".py", ".rs", ".sh", ".ts", ".tsx"}
CONFIG_EXTENSIONS = {".cfg", ".conf", ".ini", ".json", ".toml", ".yaml", ".yml", ".xml"}
JSONL_EXTENSIONS = {".jsonl", ".ndjson"}
PROJECT_DOTFILE_NAMES = {".env", ".gitignore", ".dockerignore", ".npmrc", ".yarnrc", ".editorconfig"}
WORD_OOXML_EXTENSIONS = {".docx", ".docm", ".dotx", ".dotm"}
PRESENTATION_OOXML_EXTENSIONS = {".pptx", ".pptm", ".potx", ".potm", ".ppsx", ".ppsm"}
SPREADSHEET_OOXML_EXTENSIONS = {".xlsx", ".xlsm", ".xltx", ".xltm"}
DOC_EXTENSIONS = {".doc", ".pdf", ".rtf"} | WORD_OOXML_EXTENSIONS | PRESENTATION_OOXML_EXTENSIONS
SHEET_EXTENSIONS = {".xls"} | SPREADSHEET_OOXML_EXTENSIONS
DELIMITED_TABLE_EXTENSIONS = {".csv", ".tsv"}
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
SUBTITLE_EXTENSIONS = {".srt", ".vtt"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tar.gz", ".tgz"}
NOTEBOOK_EXTENSIONS = {".ipynb"}
ARCHIVE_EMBEDDED_EXTENSIONS = DOC_EXTENSIONS | SHEET_EXTENSIONS | NOTEBOOK_EXTENSIONS | SUBTITLE_EXTENSIONS | HTML_EXTENSIONS | ARCHIVE_EXTENSIONS | JSONL_EXTENSIONS
MAX_ARCHIVE_EMBEDDED_DEPTH = 3


@dataclass(frozen=True, slots=True)
class SyncOptions:
    llm_normalize: bool = False
    env_file: str | Path | None = ".env"
    video_sample_interval_seconds: int = 5
    video_max_frames: int = 60
    video_max_duration_seconds: int = 600
    llm_limit: int | None = None
    refresh_failed: bool = True
    workers: int | None = None


@dataclass(frozen=True, slots=True)
class SyncResult:
    normalized_root: str
    source_root: str
    manifest_count: int
    llm_attempted: int
    index_path: str
    skipped_count: int = 0
    failed_count: int = 0
    errors: list[dict[str, str]] | None = None


@dataclass(frozen=True, slots=True)
class TextReadResult:
    text: str
    encoding: str
    line_endings: str


def sync_tree(
    source_root: str | Path,
    normalized_root: str | Path,
    *,
    options: SyncOptions | None = None,
    vision_client: ChatClient | None = None,
) -> SyncResult:
    options = options or SyncOptions()
    source = Path(source_root).resolve()
    normalized = Path(normalized_root).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    normalized.mkdir(parents=True, exist_ok=True)

    work_items: list[tuple[Path, bool]] = []
    manifests: list[Manifest] = []
    skipped_count = 0
    active_source_paths: set[str] = set()
    llm_attempted = 0
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        relative_path = path.relative_to(source).as_posix()
        if _should_ignore(relative_path):
            continue
        active_source_paths.add(relative_path)
        use_llm = options.llm_normalize and _is_media(path)
        if use_llm and options.llm_limit is not None and llm_attempted >= options.llm_limit:
            use_llm = False
        existing = _read_existing_manifest(normalized, relative_path)
        if existing is not None and _can_reuse_manifest(
            existing,
            source_file=path,
            normalized_root=normalized,
            llm_normalize=use_llm,
            refresh_failed=options.refresh_failed,
        ):
            manifests.append(_refresh_reused_manifest_metadata(normalized, existing, path))
            skipped_count += 1
            continue
        if use_llm:
            llm_attempted += 1
        work_items.append((path, use_llm))

    worker_count = _sync_worker_count(options, len(work_items))
    if worker_count <= 1:
        for path, use_llm in work_items:
            manifests.append(
                _normalize_file_safe(
                    source,
                    normalized,
                    path,
                    llm_normalize=use_llm,
                    vision_client=vision_client,
                    options=options,
                )
            )
    else:
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _normalize_file_safe,
                    source,
                    normalized,
                    path,
                    llm_normalize=use_llm,
                    vision_client=vision_client,
                    options=options,
                )
                for path, use_llm in work_items
            ]
            for future in as_completed(futures):
                manifests.append(future.result())
    manifests.sort(key=lambda item: item.source_path)

    _prune_stale_source_artifacts(normalized, active_source_paths)
    overview = _render_overview(manifests)
    (normalized / "_overview.md").write_text(overview, encoding="utf-8")
    from .indexer import build_index

    index_path = build_index(normalized)
    failed = [manifest for manifest in manifests if manifest.status == FileStatus.FAILED.value]
    return SyncResult(
        normalized_root=str(normalized),
        source_root=str(source),
        manifest_count=len(manifests),
        llm_attempted=llm_attempted,
        index_path=str(index_path),
        skipped_count=skipped_count,
        failed_count=len(failed),
        errors=[
            {"source_path": manifest.source_path, "error": str(manifest.error or "")[:500]}
            for manifest in failed[:50]
        ],
    )


def _sync_worker_count(options: SyncOptions, file_count: int) -> int:
    if file_count <= 1:
        return 1
    if options.workers is not None:
        return max(1, min(int(options.workers), max(file_count, 1), 16))
    cpu_count = os.cpu_count() or 4
    return max(1, min(file_count, max(2, min(cpu_count, 8))))


def _read_existing_manifest(normalized_root: Path, relative_path: str) -> Manifest | None:
    manifest_path = normalized_root / _manifest_path(relative_path)
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return Manifest.from_dict(data)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _can_reuse_manifest(
    manifest: Manifest,
    *,
    source_file: Path,
    normalized_root: Path,
    llm_normalize: bool,
    refresh_failed: bool,
) -> bool:
    if manifest.normalization_version != NORMALIZATION_VERSION:
        return False
    if manifest.status == FileStatus.FAILED.value and refresh_failed:
        return False
    if llm_normalize and manifest.status == FileStatus.PENDING.value and _is_media(source_file):
        return False
    normalized_path = (normalized_root / manifest.normalized_path).resolve()
    attributes_path = (normalized_root / manifest.attributes_path).resolve() if manifest.attributes_path else None
    try:
        normalized_path.relative_to(normalized_root.resolve())
        if attributes_path is not None:
            attributes_path.relative_to(normalized_root.resolve())
    except ValueError:
        return False
    if not normalized_path.is_file() or attributes_path is None or not attributes_path.is_file():
        return False
    stat = source_file.stat()
    current_hash = _sha256(source_file)
    if current_hash and manifest.content_hash:
        return current_hash == manifest.content_hash
    return stat.st_size == manifest.size and stat.st_mtime_ns == manifest.mtime_ns


def _refresh_reused_manifest_metadata(normalized_root: Path, manifest: Manifest, source_file: Path) -> Manifest:
    stat = source_file.stat()
    content_hash = _sha256(source_file)
    updated = Manifest(
        source_path=manifest.source_path,
        normalized_path=manifest.normalized_path,
        file_type=manifest.file_type,
        status=manifest.status,
        summary=manifest.summary,
        tags=manifest.tags,
        attributes_path=manifest.attributes_path,
        chunk_ids=manifest.chunk_ids,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        content_hash=content_hash,
        normalization_version=NORMALIZATION_VERSION,
        error=manifest.error,
        updated_at=manifest.updated_at,
    )
    write_json(normalized_root / _manifest_path(manifest.source_path), updated.to_dict())
    return updated


def _normalize_file_safe(
    source_root: Path,
    normalized_root: Path,
    source_file: Path,
    *,
    llm_normalize: bool,
    vision_client: ChatClient | None,
    options: SyncOptions,
) -> Manifest:
    try:
        return normalize_file(
            source_root,
            normalized_root,
            source_file,
            llm_normalize=llm_normalize,
            vision_client=vision_client,
            options=options,
        )
    except Exception as exc:
        return _write_failed_file_artifacts(source_root, normalized_root, source_file, exc)


def _write_failed_file_artifacts(source_root: Path, normalized_root: Path, source_file: Path, exc: Exception) -> Manifest:
    relative_path = source_file.relative_to(source_root).as_posix()
    normalized_path = _normalized_markdown_path(relative_path)
    attributes_path = _attributes_path(relative_path)
    markdown_file = normalized_root / normalized_path
    attributes_file = normalized_root / attributes_path
    manifest_file = normalized_root / _manifest_path(relative_path)
    try:
        stat = source_file.stat()
        size = stat.st_size
        mtime_ns = stat.st_mtime_ns
    except OSError:
        size = 0
        mtime_ns = 0
    try:
        content_hash = _sha256(source_file)
    except Exception:
        content_hash = None
    error = str(exc)
    attributes = _base_attributes(relative_path, normalized_path, source_file)
    attributes.status = FileStatus.FAILED.value
    attributes.summary = "Normalization failed before file artifacts could be generated."
    attributes.error = error
    attributes.tags = _dedupe([source_file.suffix.lower().lstrip(".") or "file", "normalization_failed"])
    markdown = f"# {source_file.name}\n\nNormalization failed but sync continued.\n\nError: {error}\n"
    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    write_json(attributes_file, attributes.to_dict())
    manifest = Manifest(
        source_path=relative_path,
        normalized_path=normalized_path,
        file_type=source_file.suffix.lower().lstrip(".") or "file",
        status=FileStatus.FAILED.value,
        summary=attributes.summary,
        tags=attributes.tags,
        attributes_path=attributes_path,
        chunk_ids=[],
        size=size,
        mtime_ns=mtime_ns,
        content_hash=content_hash,
        error=error,
    )
    write_json(manifest_file, manifest.to_dict())
    return manifest


def _prune_stale_source_artifacts(normalized_root: Path, active_source_paths: set[str]) -> None:
    for manifest_path in sorted(normalized_root.rglob("*.manifest.json")):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if data.get("source_kind"):
            continue
        source_path = str(data.get("source_path") or "").replace("\\", "/").strip("/")
        if not source_path or source_path in active_source_paths:
            continue
        for key in ("normalized_path", "attributes_path"):
            relative = str(data.get(key) or "").replace("\\", "/").strip("/")
            if not relative:
                continue
            target = (normalized_root / relative).resolve()
            try:
                target.relative_to(normalized_root.resolve())
            except ValueError:
                continue
            if target.is_file():
                target.unlink(missing_ok=True)
        manifest_path.unlink(missing_ok=True)


def normalize_file(
    source_root: Path,
    normalized_root: Path,
    source_file: Path,
    *,
    llm_normalize: bool = False,
    vision_client: ChatClient | None = None,
    options: SyncOptions | None = None,
) -> Manifest:
    options = options or SyncOptions()
    relative_path = source_file.relative_to(source_root).as_posix()
    normalized_path = _normalized_markdown_path(relative_path)
    attributes_path = _attributes_path(relative_path)
    markdown_file = normalized_root / normalized_path
    attributes_file = normalized_root / attributes_path
    manifest_file = normalized_root / _manifest_path(relative_path)
    stat = source_file.stat()
    content_hash = _sha256(source_file)

    attributes = _base_attributes(relative_path, normalized_path, source_file)
    archive_suffix = _archive_suffix(source_file.name)
    try:
        if source_file.suffix.lower() in IMAGE_EXTENSIONS:
            markdown, attributes = _normalize_image(source_file, attributes, llm_normalize, vision_client)
        elif source_file.suffix.lower() in VIDEO_EXTENSIONS:
            markdown, attributes = _normalize_video(source_file, attributes, llm_normalize, vision_client, options)
        elif source_file.suffix.lower() in SUBTITLE_EXTENSIONS:
            markdown, attributes = _normalize_subtitle(source_file, attributes)
        elif source_file.suffix.lower() in DELIMITED_TABLE_EXTENSIONS:
            markdown, attributes = _normalize_delimited_table(source_file, attributes)
        elif source_file.suffix.lower() == ".xls":
            markdown, attributes = _normalize_xls(source_file, attributes)
        elif source_file.suffix.lower() in SPREADSHEET_OOXML_EXTENSIONS:
            markdown, attributes = _normalize_xlsx(source_file, attributes)
        elif source_file.suffix.lower() in WORD_OOXML_EXTENSIONS:
            markdown, attributes = _normalize_docx(source_file, attributes)
        elif source_file.suffix.lower() == ".doc":
            markdown, attributes = _normalize_legacy_doc(source_file, attributes)
        elif source_file.suffix.lower() == ".rtf":
            markdown, attributes = _normalize_rtf(source_file, attributes)
        elif source_file.suffix.lower() in PRESENTATION_OOXML_EXTENSIONS:
            markdown, attributes = _normalize_pptx(source_file, attributes)
        elif source_file.suffix.lower() == ".pdf":
            markdown, attributes = _normalize_pdf(source_file, attributes, llm_normalize=llm_normalize, vision_client=vision_client)
        elif archive_suffix in ARCHIVE_EXTENSIONS:
            markdown, attributes = _normalize_zip(source_file, attributes) if archive_suffix == ".zip" else _normalize_tar(source_file, attributes)
        elif source_file.suffix.lower() in NOTEBOOK_EXTENSIONS:
            markdown, attributes = _normalize_ipynb(source_file, attributes)
        elif source_file.suffix.lower() in JSONL_EXTENSIONS:
            markdown, attributes = _normalize_jsonl(source_file, attributes)
        elif source_file.suffix.lower() in HTML_EXTENSIONS:
            markdown, attributes = _normalize_html(source_file, attributes)
        elif _is_project_dotfile(source_file.name):
            markdown, attributes = _normalize_text(source_file, attributes)
        elif source_file.suffix.lower() in TEXT_EXTENSIONS:
            markdown, attributes = _normalize_text(source_file, attributes)
        else:
            markdown = _unsupported_markdown(source_file.name, relative_path)
            attributes.status = FileStatus.UNSUPPORTED.value
            attributes.summary = "Unsupported or binary file; content was not read into the mirror."
            attributes.tags = _dedupe([source_file.suffix.lower().lstrip(".") or "binary", "unsupported"])
    except Exception as exc:
        if not llm_normalize and source_file.suffix.lower() in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | {".pdf"}):
            markdown = f"# {source_file.name}\n\nVisual/text LLM normalization pending.\n\nError before LLM fallback: {exc}\n"
            attributes.status = FileStatus.PENDING.value
            attributes.summary = "Visual/text LLM normalization pending."
            attributes.error = str(exc)
            attributes.tags = _dedupe([source_file.suffix.lower().lstrip(".") or "media", "visual_llm_pending", *attributes.tags])
        else:
            markdown = f"# {source_file.name}\n\nNormalization failed but sync continued.\n\nError: {exc}\n"
            attributes.status = FileStatus.FAILED.value
            attributes.summary = "Normalization failed."
            attributes.error = str(exc)

    markdown_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_file.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    write_json(attributes_file, attributes.to_dict())
    manifest = Manifest(
        source_path=relative_path,
        normalized_path=normalized_path,
        file_type=source_file.suffix.lower().lstrip(".") or "file",
        status=attributes.status,
        summary=attributes.summary,
        tags=attributes.tags,
        attributes_path=attributes_path,
        chunk_ids=[chunk.chunk_id for chunk in attributes.chunks],
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        content_hash=content_hash,
        error=attributes.error,
    )
    write_json(manifest_file, manifest.to_dict())
    return manifest


def _normalize_text(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    text = read_result.text
    suffix = source_file.suffix.lower()
    evidence_type = _evidence_type_for_path(attributes.source_path, suffix)
    symbols = _extract_symbols(text, suffix)
    imports = _extract_imports(text, suffix)
    config_keys = _extract_config_keys(text, suffix)
    symbol_details = _extract_symbol_details(text, suffix)
    markdown_meta = _extract_markdown_metadata(text) if suffix in MARKDOWN_EXTENSIONS else {}
    if markdown_meta:
        symbols = _dedupe([*symbols, *[item["name"] for item in markdown_meta.get("headings", [])]])[:80]
        config_keys = _dedupe([*config_keys, *markdown_meta.get("front_matter_keys", [])])[:100]
        symbol_details = _dedupe_symbol_details([*symbol_details, *markdown_meta.get("symbol_details", [])])
    tags = _dedupe(
        [
            suffix.lstrip("."),
            *(["markdown", "headings"] if markdown_meta.get("headings") else []),
            *(["front_matter"] if markdown_meta.get("front_matter_keys") else []),
            *(["tasks"] if markdown_meta.get("tasks") else []),
            *(["links"] if markdown_meta.get("links") else []),
            *(_dotfile_tags(source_file.name) if _is_project_dotfile(source_file.name) else []),
            f"encoding:{read_result.encoding}",
            f"line_endings:{read_result.line_endings}",
            *symbols[:12],
            *config_keys[:8],
        ]
    )
    chunks = (
        _chunk_markdown_sections(attributes.source_path, attributes.normalized_path, text, evidence_type=evidence_type, tags=tags)
        if suffix in MARKDOWN_EXTENSIONS
        else _chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=evidence_type, tags=tags)
    )
    attributes.summary = _summary(text)
    attributes.tags = tags
    attributes.symbols = symbols
    attributes.imports = imports
    attributes.config_keys = config_keys
    attributes.symbol_details = symbol_details
    attributes.chunks = chunks
    body = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        f"Encoding: `{read_result.encoding}`",
        "",
        f"Line endings: `{read_result.line_endings}`",
        "",
        "## Summary",
        "",
        attributes.summary,
        "",
    ]
    if symbols:
        body.extend(["## Symbols", "", ", ".join(f"`{item}`" for item in symbols[:40]), ""])
    if symbol_details:
        body.extend(
            [
                "## Symbol Details",
                "",
                *[
                    f"- `{item['name']}` ({item['kind']}) at L{item['line']}"
                    for item in symbol_details[:80]
                ],
                "",
            ]
        )
    if imports:
        body.extend(["## Imports", "", ", ".join(f"`{item}`" for item in imports[:40]), ""])
    if markdown_meta.get("front_matter_keys"):
        body.extend(["## Front Matter Keys", "", ", ".join(f"`{item}`" for item in markdown_meta["front_matter_keys"][:60]), ""])
    if markdown_meta.get("tasks"):
        body.extend(
            [
                "## Tasks",
                "",
                *[
                    f"- [{'x' if item['checked'] else ' '}] L{item['line']} {item['text']}"
                    for item in markdown_meta["tasks"][:80]
                ],
                "",
            ]
        )
    if markdown_meta.get("links"):
        body.extend(
            [
                "## Links",
                "",
                *[
                    f"- L{item['line']} [{item['label']}]({item['url']})"
                    for item in markdown_meta["links"][:80]
                ],
                "",
            ]
        )
    body.extend(["## Content", "", text])
    return "\n".join(body), attributes


def _normalize_html(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    parsed = _HTMLDocumentParser().parse(read_result.text)
    title = parsed["title"] or source_file.name
    visible_text = parsed["text"]
    links = parsed["links"]
    tables = parsed["tables"]
    table_sections: list[str] = []
    table_chunks: list[Chunk] = []
    for table_index, rows in enumerate(tables[:20], start=1):
        if not rows:
            continue
        table_markdown = "\n".join(_table_to_markdown(rows[:80]))
        table_sections.extend([f"### Table {table_index}", "", table_markdown, ""])
        if table_markdown.strip():
            table_chunks.append(
                Chunk(
                    chunk_id=stable_id(f"{attributes.source_path}:table:{table_index}:{table_markdown[:160]}", prefix="chk_"),
                    source_path=attributes.source_path,
                    normalized_path=attributes.normalized_path,
                    span=f"table:{table_index}",
                    text=table_markdown,
                    summary=_summary(table_markdown, limit=160),
                    tags=_dedupe(["html", "table", f"table:{table_index}", title])[:20],
                    evidence_type=EvidenceType.DATA.value,
                )
            )
    link_lines = [f"- [{label}]({href})" if label else f"- {href}" for label, href in links[:80]]
    body_parts = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        f"Title: `{title}`",
        "",
        f"Encoding: `{read_result.encoding}`",
        "",
        "## Visible Text",
        "",
        visible_text or "[no visible text extracted]",
        "",
    ]
    if link_lines:
        body_parts.extend(["## Links", "", *link_lines, ""])
    if table_sections:
        body_parts.extend(["## Tables", "", *table_sections])
    doc_searchable = "\n\n".join(
        part
        for part in [
            title,
            visible_text,
            "\n".join(f"{label} {href}" for label, href in links),
        ]
        if part
    )
    full_searchable = "\n\n".join(part for part in [doc_searchable, "\n\n".join(table_sections)] if part)
    tags = _dedupe(
        [
            "html",
            "document",
            f"encoding:{read_result.encoding}",
            *(["table"] if table_sections else []),
            *(["links"] if links else []),
            title,
        ]
    )
    attributes.summary = _summary(full_searchable or "HTML document.")
    attributes.tags = tags
    attributes.chunks = [
        *_chunk_text(attributes.source_path, attributes.normalized_path, doc_searchable, evidence_type=EvidenceType.DOC.value, tags=tags),
        *table_chunks,
    ]
    return "\n".join(body_parts), attributes


class _HTMLDocumentParser(HTMLParser):
    BLOCK_TAGS = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "caption",
        "div",
        "figcaption",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "li",
        "main",
        "p",
        "section",
        "td",
        "th",
        "tr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.tables: list[list[list[str]]] = []
        self._ignored_depth = 0
        self._in_title = False
        self._current_link: dict[str, Any] | None = None
        self._table_depth = 0
        self._current_table: list[list[str]] | None = None
        self._current_row: list[str] | None = None
        self._current_cell: list[str] | None = None

    def parse(self, text: str) -> dict[str, Any]:
        self.feed(text)
        if self._current_table and any(any(cell.strip() for cell in row) for row in self._current_table):
            self.tables.append(self._current_table)
        visible_text = _clean_extracted_text(" ".join(self.text_parts))
        return {
            "title": _clean_cell(" ".join(self.title_parts)),
            "text": visible_text,
            "links": _dedupe_links(self.links),
            "tables": self.tables[:40],
        }

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attrs_dict = {name.lower(): value or "" for name, value in attrs}
        if tag in {"script", "style", "noscript", "template", "svg", "canvas"}:
            self._ignored_depth += 1
            return
        if self._ignored_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag == "a":
            href = attrs_dict.get("href", "").strip()
            if href:
                self._current_link = {"href": href, "text": []}
        if tag == "table":
            self._table_depth += 1
            self._current_table = []
        elif tag == "tr" and self._current_table is not None:
            self._current_row = []
        elif tag in {"td", "th"} and self._current_row is not None:
            self._current_cell = []
        if tag in self.BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "template", "svg", "canvas"} and self._ignored_depth:
            self._ignored_depth -= 1
            return
        if self._ignored_depth:
            return
        if tag == "title":
            self._in_title = False
        if tag == "a" and self._current_link is not None:
            label = _clean_cell(" ".join(self._current_link["text"]))
            self.links.append((label, str(self._current_link["href"])))
            self._current_link = None
        if tag in {"td", "th"} and self._current_cell is not None and self._current_row is not None:
            self._current_row.append(_clean_cell(" ".join(self._current_cell)))
            self._current_cell = None
        elif tag == "tr" and self._current_row is not None and self._current_table is not None:
            if any(value.strip() for value in self._current_row):
                self._current_table.append(self._current_row)
            self._current_row = None
        elif tag == "table" and self._current_table is not None:
            if any(any(cell.strip() for cell in row) for row in self._current_table):
                self.tables.append(self._current_table)
            self._current_table = None
            if self._table_depth:
                self._table_depth -= 1
        if tag in self.BLOCK_TAGS:
            self.text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._ignored_depth:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_title:
            self.title_parts.append(cleaned)
        if self._current_link is not None:
            self._current_link["text"].append(cleaned)
        if self._current_cell is not None:
            self._current_cell.append(cleaned)
        if not self._table_depth:
            self.text_parts.append(cleaned)


def _dedupe_links(links: list[tuple[str, str]]) -> list[tuple[str, str]]:
    result: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for label, href in links:
        key = (label.casefold(), href.casefold())
        if href and key not in seen:
            seen.add(key)
            result.append((label, href))
    return result


def _normalize_ipynb(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    data = json.loads(source_file.read_text(encoding="utf-8"))
    cells = data.get("cells") if isinstance(data, dict) else []
    if not isinstance(cells, list):
        cells = []
    markdown: list[str] = [f"# {source_file.name}", "", f"Source: `{attributes.source_path}`", ""]
    chunks: list[Chunk] = []
    symbols: list[str] = []
    imports: list[str] = []
    symbol_details: list[dict[str, Any]] = []
    markdown_count = 0
    code_count = 0
    output_count = 0
    for index, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict):
            continue
        cell_type = str(cell.get("cell_type") or "raw")
        source_text = _notebook_source_text(cell.get("source"))
        outputs_text = _notebook_outputs_text(cell.get("outputs"))
        markdown.extend([f"## Cell {index} ({cell_type})", ""])
        if source_text:
            language = "python" if cell_type == "code" else "markdown" if cell_type == "markdown" else "text"
            markdown.extend([f"```{language}", source_text, "```", ""])
        if outputs_text:
            markdown.extend(["### Outputs", "", "```text", outputs_text, "```", ""])
        if cell_type == "markdown":
            markdown_count += 1
            cell_text = source_text
            evidence_type = EvidenceType.DOC.value
        elif cell_type == "code":
            code_count += 1
            if outputs_text:
                output_count += 1
            cell_text = "\n".join(part for part in [source_text, outputs_text and f"# Outputs\n{outputs_text}"] if part)
            evidence_type = EvidenceType.RUNTIME_CODE.value
            symbols.extend(_extract_symbols(source_text, ".py"))
            imports.extend(_extract_imports(source_text, ".py"))
            for item in _extract_symbol_details(source_text, ".py"):
                copied = dict(item)
                copied["cell"] = index
                symbol_details.append(copied)
        else:
            cell_text = source_text
            evidence_type = EvidenceType.GENERIC.value
        if cell_text.strip():
            chunks.append(
                Chunk(
                    chunk_id=stable_id(f"{attributes.source_path}:cell:{index}:{cell_text[:160]}", prefix="chk_"),
                    source_path=attributes.source_path,
                    normalized_path=attributes.normalized_path,
                    span=f"C{index}:{cell_type}",
                    text=cell_text,
                    summary=_summary(cell_text, limit=160),
                    tags=_dedupe(["ipynb", "notebook", cell_type, f"cell:{index}"]),
                    evidence_type=evidence_type,
                )
            )
    full_text = "\n".join(markdown)
    attributes.summary = f"Notebook with {len(cells)} cells: {markdown_count} markdown, {code_count} code, {output_count} with outputs."
    attributes.tags = _dedupe(["ipynb", "notebook", f"cells:{len(cells)}", f"markdown:{markdown_count}", f"code:{code_count}", *(["outputs"] if output_count else []), *symbols[:8]])
    attributes.symbols = _dedupe(symbols)[:80]
    attributes.imports = _dedupe(imports)[:80]
    attributes.symbol_details = symbol_details[:160]
    attributes.chunks = chunks or _chunk_text(attributes.source_path, attributes.normalized_path, full_text, evidence_type=EvidenceType.GENERIC.value, tags=attributes.tags)
    return full_text, attributes


def _notebook_source_text(value: Any) -> str:
    if isinstance(value, str):
        return value.replace("\r\n", "\n")
    if isinstance(value, list):
        return "".join(str(item) for item in value).replace("\r\n", "\n")
    return ""


def _notebook_outputs_text(value: Any) -> str:
    if not isinstance(value, list):
        return ""
    parts: list[str] = []
    for item in value[:20]:
        if not isinstance(item, dict):
            continue
        for key in ("text", "ename", "evalue"):
            text = _notebook_source_text(item.get(key))
            if text.strip():
                parts.append(text.strip())
        data = item.get("data")
        if isinstance(data, dict):
            for mime in ("text/plain", "text/markdown", "application/json"):
                text = _notebook_source_text(data.get(mime))
                if text.strip():
                    parts.append(text.strip())
    return "\n".join(parts)


def _read_text_with_metadata(source_file: Path) -> TextReadResult:
    return _decode_text_bytes(source_file.read_bytes())


def _detect_line_endings(text: str) -> str:
    crlf_count = text.count("\r\n")
    lf_count = text.count("\n") - crlf_count
    return "CRLF" if crlf_count > lf_count else "LF"


def _looks_like_utf16le(sample: bytes) -> bool:
    if len(sample) < 8:
        return False
    even_nuls = sum(1 for index in range(0, len(sample), 2) if sample[index] == 0)
    odd_nuls = sum(1 for index in range(1, len(sample), 2) if sample[index] == 0)
    pairs = max(len(sample) // 2, 1)
    return odd_nuls / pairs > 0.2 and odd_nuls > even_nuls * 2


def _looks_like_utf16be(sample: bytes) -> bool:
    if len(sample) < 8:
        return False
    even_nuls = sum(1 for index in range(0, len(sample), 2) if sample[index] == 0)
    odd_nuls = sum(1 for index in range(1, len(sample), 2) if sample[index] == 0)
    pairs = max(len(sample) // 2, 1)
    return even_nuls / pairs > 0.2 and even_nuls > odd_nuls * 2


def _normalize_image(
    source_file: Path,
    attributes: Attributes,
    llm_normalize: bool,
    vision_client: ChatClient | None,
) -> tuple[str, Attributes]:
    metadata = _image_metadata(source_file)
    attributes.tags = _dedupe(["image", source_file.suffix.lower().lstrip("."), *[f"{k}:{v}" for k, v in metadata.items()]])
    attributes.summary = "Image media; visual LLM normalization pending."
    attributes.status = FileStatus.PENDING.value
    if llm_normalize and vision_client is not None:
        try:
            enrichment = _ask_media_llm(vision_client, source_file, attributes, media_kind="image")
            _apply_media_enrichment(attributes, enrichment, model=getattr(vision_client, "model", "vision"))
        except Exception as exc:
            attributes.status = FileStatus.FAILED.value
            attributes.error = str(exc)
            attributes.summary = "Image media; visual LLM normalization failed."
            attributes.tags = _dedupe([*attributes.tags, "llm_failed"])
    _ensure_media_chunks(attributes, metadata=metadata)
    markdown = _media_markdown(source_file.name, attributes, metadata=metadata)
    return markdown, attributes


def _normalize_video(
    source_file: Path,
    attributes: Attributes,
    llm_normalize: bool,
    vision_client: ChatClient | None,
    options: SyncOptions,
) -> tuple[str, Attributes]:
    attributes.tags = _dedupe(["video", source_file.suffix.lower().lstrip(".")])
    attributes.summary = "Video media; visual LLM normalization pending."
    attributes.status = FileStatus.PENDING.value
    frame_paths: list[str] = []
    if llm_normalize and vision_client is not None:
        frame_paths = extract_video_frames(
            source_file,
            interval_seconds=options.video_sample_interval_seconds,
            max_frames=options.video_max_frames,
            max_duration_seconds=options.video_max_duration_seconds,
        )
        try:
            if not frame_paths:
                raise RuntimeError("ffmpeg keyframe extraction produced no frames")
            enrichment = _ask_video_llm(vision_client, frame_paths, attributes, options)
            _apply_media_enrichment(attributes, enrichment, model=getattr(vision_client, "model", "vision"))
        except Exception as exc:
            attributes.status = FileStatus.PENDING.value
            attributes.error = str(exc)
            attributes.summary = "Video media; visual LLM normalization pending."
            attributes.tags = _dedupe([*attributes.tags, "visual_llm_pending", "llm_failed"])
        finally:
            if frame_paths:
                shutil.rmtree(Path(frame_paths[0]).parent, ignore_errors=True)
    metadata = {"sample_interval_seconds": options.video_sample_interval_seconds}
    if frame_paths:
        metadata["sampled_frame_count"] = len(frame_paths)
        attributes.tags = _dedupe([*attributes.tags, f"sample_interval:{options.video_sample_interval_seconds}s", f"sampled_frames:{len(frame_paths)}"])
    _ensure_media_chunks(attributes, metadata=metadata)
    markdown = _media_markdown(source_file.name, attributes, metadata=metadata)
    return markdown, attributes


def _normalize_subtitle(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    segments = _parse_subtitle_segments(read_result.text, source_file.suffix.lower())
    transcript = "\n\n".join(f"[{item['time']}] {item['text']}" for item in segments)
    tags = _dedupe(
        [
            "subtitle",
            "transcript",
            "media",
            source_file.suffix.lower().lstrip("."),
            f"encoding:{read_result.encoding}",
            f"segments:{len(segments)}",
        ]
    )
    attributes.summary = _summary(transcript or "Subtitle transcript.")
    attributes.tags = tags
    attributes.segments = segments
    attributes.chunks = [
        Chunk(
            chunk_id=stable_id(f"{attributes.source_path}:{item['time']}:{item['text']}", prefix="chk_"),
            source_path=attributes.source_path,
            normalized_path=attributes.normalized_path,
            span=str(item["time"]),
            text=f"Subtitle segment {item['time']}\n\n{item['text']}",
            summary=_summary(str(item["text"]), limit=160),
            tags=_dedupe([*tags, f"segment:{index}"])[:20],
            evidence_type=EvidenceType.MEDIA.value,
        )
        for index, item in enumerate(segments, start=1)
    ]
    if not attributes.chunks:
        attributes.status = FileStatus.FAILED.value
        attributes.error = "no subtitle segments extracted"
        attributes.tags = _dedupe([*tags, "text_extraction_failed"])
        attributes.chunks = _chunk_text(
            attributes.source_path,
            attributes.normalized_path,
            read_result.text,
            evidence_type=EvidenceType.MEDIA.value,
            tags=attributes.tags,
        )
    body = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        f"Encoding: `{read_result.encoding}`",
        "",
        "## Timeline",
        "",
    ]
    for item in segments:
        body.extend([f"### {item['time']}", "", str(item["text"]), ""])
    if not segments:
        body.extend(["[no subtitle segments extracted]", ""])
    return "\n".join(body), attributes


def _parse_subtitle_segments(text: str, suffix: str) -> list[dict[str, Any]]:
    lines = [line.rstrip("\ufeff") for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    segments: list[dict[str, Any]] = []
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if not line or line == "WEBVTT" or line.startswith(("NOTE", "STYLE", "REGION")):
            index += 1
            continue
        if suffix == ".srt" and line.isdigit():
            index += 1
            if index >= len(lines):
                break
            line = lines[index].strip()
        if "-->" not in line:
            maybe_cue_id = line
            index += 1
            if index >= len(lines):
                break
            line = lines[index].strip()
            if "-->" not in line:
                continue
            cue_id = maybe_cue_id
        else:
            cue_id = ""
        start, end = _parse_subtitle_timing(line)
        if not start and not end:
            index += 1
            continue
        index += 1
        text_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index].strip())
            index += 1
        segment_text = _clean_subtitle_text(" ".join(text_lines))
        if segment_text:
            time_label = f"{start}-{end}" if end else start
            item: dict[str, Any] = {"time": time_label, "start": start, "end": end, "text": segment_text}
            if cue_id:
                item["cue_id"] = cue_id
            segments.append(item)
        index += 1
    return segments[:2000]


def _parse_subtitle_timing(line: str) -> tuple[str, str]:
    parts = line.split("-->", 1)
    if len(parts) != 2:
        return "", ""
    start = _normalize_subtitle_timestamp(parts[0].strip())
    end = _normalize_subtitle_timestamp(parts[1].split()[0].strip())
    return start, end


def _normalize_subtitle_timestamp(value: str) -> str:
    value = value.replace(",", ".")
    if re.fullmatch(r"\d{2}:\d{2}\.\d{3}", value):
        return f"00:{value}"
    return value


def _clean_subtitle_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{\\.*?\}", " ", text)
    return " ".join(text.split())


def _normalize_docx(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    sections: list[tuple[str, list[str]]] = []
    table_sections: list[str] = []
    link_sections: list[str] = []
    link_details: list[dict[str, Any]] = []
    alt_texts: list[dict[str, str]] = []
    comments: list[dict[str, str]] = []
    tracked_changes: list[dict[str, str]] = []
    content_controls: list[dict[str, Any]] = []
    part_tags: list[str] = []
    metadata: dict[str, str] = {}
    with zipfile.ZipFile(source_file) as archive:
        metadata = _extract_ooxml_docprops(archive)
        parts = _docx_content_parts(archive)
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        for label, part_name in parts:
            root = ElementTree.fromstring(archive.read(part_name))
            relationships = _docx_relationships(archive, part_name)
            alt_texts.extend(_extract_ooxml_docpr_alt_text(root, label=label))
            if part_name.endswith("comments.xml"):
                comments.extend(_extract_docx_comments(root, ns, label=label))
            tracked_changes.extend(_extract_docx_tracked_changes(root, ns, label=label))
            content_controls.extend(_extract_docx_content_controls(root, ns, label=label))
            paragraphs = _extract_docx_paragraphs(root, ns)
            if paragraphs:
                sections.append((label, paragraphs))
            tables = _extract_docx_tables(root, ns)
            if tables:
                part_tags.append(_docx_part_tag(label))
            for table_index, rows in enumerate(tables, start=1):
                table_sections.append(f"### {label} Table {table_index}")
                table_sections.extend(_table_to_markdown(rows))
                table_sections.append("")
            links = _extract_docx_hyperlinks(root, ns, relationships, part_label=label)
            if links:
                part_tags.append("links")
            for link in links:
                line = f"- {label}: [{link['label']}]({link['target']})"
                if link.get("anchor"):
                    line += f" anchor={link['anchor']}"
                link_sections.append(line)
                link_details.append({"name": link["label"], "kind": "link", "line": 0})
    body_parts: list[str] = []
    if metadata:
        body_parts.append("## Metadata")
        body_parts.append("")
        body_parts.append(_render_ooxml_metadata(metadata))
    for label, paragraphs in sections:
        body_parts.append(f"## {label}")
        body_parts.append("")
        body_parts.append("\n".join(paragraphs))
    if table_sections:
        body_parts.append("## Tables")
        body_parts.append("")
        body_parts.append("\n".join(table_sections).strip())
    if link_sections:
        body_parts.append("## Links")
        body_parts.append("")
        body_parts.append("\n".join(link_sections))
    if alt_texts:
        body_parts.append("## Media Descriptions")
        body_parts.append("")
        body_parts.append(_render_ooxml_alt_texts(alt_texts))
    if comments:
        body_parts.append("## Comments")
        body_parts.append("")
        body_parts.append(_render_docx_comments(comments))
    if tracked_changes:
        body_parts.append("## Tracked Changes")
        body_parts.append("")
        body_parts.append(_render_docx_tracked_changes(tracked_changes))
    if content_controls:
        body_parts.append("## Content Controls")
        body_parts.append("")
        body_parts.append(_render_docx_content_controls(content_controls))
    text = "\n\n".join(part for part in body_parts if part)
    tags = [source_file.suffix.lower().lstrip(".") or "docx", "docx", "document"]
    if metadata:
        tags.append("metadata")
    tags.extend(_docx_part_tag(label) for label, paragraphs in sections if paragraphs)
    if table_sections:
        tags.append("table")
    if link_sections:
        tags.append("links")
    if alt_texts:
        tags.append("alt_text")
    if comments:
        tags.append("comment")
    if tracked_changes:
        tags.append("tracked_changes")
    if content_controls:
        tags.append("content_controls")
    tags.extend(part_tags)
    attributes.summary = _summary(text or "DOCX document.")
    attributes.tags = _dedupe(tags)
    attributes.symbol_details = _dedupe_symbol_details(
        [
            *attributes.symbol_details,
            *_metadata_symbol_details(metadata),
            *link_details,
            *_alt_text_symbol_details(alt_texts),
            *_docx_comment_symbol_details(comments),
            *_tracked_change_symbol_details(tracked_changes),
            *_content_control_symbol_details(content_controls),
        ]
    )
    attributes.chunks = []
    if metadata:
        attributes.chunks.append(_metadata_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_metadata(metadata), attributes.tags, EvidenceType.DOC.value))
    if alt_texts:
        attributes.chunks.append(_alt_text_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_alt_texts(alt_texts), attributes.tags, EvidenceType.DOC.value))
    if comments:
        attributes.chunks.append(_docx_comments_chunk(attributes.source_path, attributes.normalized_path, _render_docx_comments(comments), attributes.tags))
    if tracked_changes:
        attributes.chunks.append(_tracked_changes_chunk(attributes.source_path, attributes.normalized_path, _render_docx_tracked_changes(tracked_changes), attributes.tags))
    if content_controls:
        attributes.chunks.append(_content_controls_chunk(attributes.source_path, attributes.normalized_path, _render_docx_content_controls(content_controls), attributes.tags))
    attributes.chunks.extend(_chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=EvidenceType.DOC.value, tags=attributes.tags))
    return f"# {source_file.name}\n\n{text}\n", attributes


def _normalize_rtf(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    try:
        from striprtf.striprtf import rtf_to_text

        text = rtf_to_text(read_result.text).strip()
        extractor = "striprtf"
    except Exception:
        text = _strip_rtf_basic(read_result.text).strip()
        extractor = "basic_rtf"
    tags = _dedupe(
        [
            "rtf",
            "document",
            f"extractor:{extractor}",
            f"encoding:{read_result.encoding}",
            f"line_endings:{read_result.line_endings}",
        ]
    )
    if not text:
        attributes.status = FileStatus.FAILED.value
        attributes.error = "no RTF text extracted"
        attributes.summary = "RTF text extraction failed."
        attributes.tags = _dedupe([*tags, "text_extraction_failed"])
        return f"# {source_file.name}\n\nRTF text extraction failed.\n", attributes
    return _document_markdown(source_file.name, attributes, text, tags=tags, title="RTF Text")


def _strip_rtf_basic(text: str) -> str:
    output: list[str] = []
    index = 0
    skip_stack: list[bool] = []
    skip_destination = False
    ignorable_destinations = {
        "fonttbl",
        "colortbl",
        "stylesheet",
        "info",
        "pict",
        "object",
        "header",
        "footer",
    }
    while index < len(text):
        char = text[index]
        if char == "{":
            skip_stack.append(skip_destination)
            index += 1
            continue
        if char == "}":
            skip_destination = skip_stack.pop() if skip_stack else False
            index += 1
            continue
        if char == "\\":
            if index + 1 >= len(text):
                break
            next_char = text[index + 1]
            if next_char in "\\{}":
                if not skip_destination:
                    output.append(next_char)
                index += 2
                continue
            if next_char == "'":
                hex_value = text[index + 2 : index + 4]
                if len(hex_value) == 2 and not skip_destination:
                    try:
                        output.append(bytes.fromhex(hex_value).decode("cp1252", errors="replace"))
                    except ValueError:
                        pass
                index += 4
                continue
            match = re.match(r"\\([a-zA-Z]+)(-?\d+)?[ ]?", text[index:])
            if not match:
                index += 2
                continue
            word = match.group(1)
            param = match.group(2)
            index += len(match.group(0))
            if word == "u" and param and not skip_destination:
                codepoint = int(param)
                if codepoint < 0:
                    codepoint += 65536
                output.append(chr(codepoint))
                continue
            if word in {"par", "line"} and not skip_destination:
                output.append("\n")
            elif word in {"tab"} and not skip_destination:
                output.append("\t")
            elif word in ignorable_destinations:
                skip_destination = True
            continue
        if not skip_destination and char not in "\r\n":
            output.append(char)
        index += 1
    return _clean_extracted_text("".join(output))


def _normalize_legacy_doc(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    raw = source_file.read_bytes()
    extractor = "byte_runs"
    stream_errors: list[str] = []
    candidates: list[str] = []
    if raw.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        try:
            import olefile

            with olefile.OleFileIO(source_file) as ole:
                for stream_name in ole.listdir(streams=True, storages=False):
                    joined_name = "/".join(stream_name)
                    if not any(token in joined_name.casefold() for token in ("worddocument", "table", "summary")):
                        continue
                    with ole.openstream(stream_name) as stream:
                        candidates.append(_extract_text_from_binary_runs(stream.read()))
            extractor = "olefile_byte_runs"
        except Exception as exc:
            stream_errors.append(str(exc))
            candidates.append(_extract_text_from_binary_runs(raw))
    else:
        candidates.append(_extract_text_from_binary_runs(raw))
    text = _clean_extracted_text("\n".join(item for item in candidates if item.strip()))
    tags = _dedupe(["doc", "document", "legacy_word", f"extractor:{extractor}"])
    if not text:
        attributes.status = FileStatus.FAILED.value
        attributes.error = "; ".join(stream_errors) or "no legacy DOC text extracted"
        attributes.summary = "Legacy DOC text extraction failed."
        attributes.tags = _dedupe([*tags, "text_extraction_failed"])
        return f"# {source_file.name}\n\nLegacy DOC text extraction failed.\n\nError: {attributes.error}\n", attributes
    if stream_errors:
        attributes.error = "; ".join(stream_errors)
        tags.append("partial_extraction")
    return _document_markdown(source_file.name, attributes, text, tags=tags, title="Legacy Word Text")


def _extract_text_from_binary_runs(raw: bytes) -> str:
    pieces: list[str] = []
    for encoding in ("utf-16le", "utf-16be"):
        decoded = raw.decode(encoding, errors="ignore")
        pieces.extend(_printable_runs(decoded, min_length=4))
    decoded_latin = raw.decode("latin-1", errors="ignore")
    pieces.extend(_printable_runs(decoded_latin, min_length=6))
    return "\n".join(_dedupe(pieces))


def _printable_runs(text: str, *, min_length: int) -> list[str]:
    runs: list[str] = []
    current: list[str] = []
    for char in text:
        if char in "\t\n\r" or (char.isprintable() and not char.isspace()) or char == " ":
            current.append(char if char not in "\r" else "\n")
        else:
            value = _clean_extracted_text("".join(current))
            if len(value) >= min_length:
                runs.append(value)
            current = []
    value = _clean_extracted_text("".join(current))
    if len(value) >= min_length:
        runs.append(value)
    return runs[:200]


def _clean_extracted_text(text: str) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    cleaned = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _document_markdown(
    filename: str,
    attributes: Attributes,
    text: str,
    *,
    tags: list[str],
    title: str,
) -> tuple[str, Attributes]:
    attributes.summary = _summary(text)
    attributes.tags = _dedupe(tags)
    attributes.chunks = _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        text,
        evidence_type=EvidenceType.DOC.value,
        tags=attributes.tags,
    )
    return f"# {filename}\n\n## {title}\n\n{text}\n", attributes


def _docx_content_parts(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    names = set(archive.namelist())
    parts: list[tuple[str, str]] = []
    if "word/document.xml" in names:
        parts.append(("Main Document", "word/document.xml"))
    prefixes = [
        ("Header", "word/header"),
        ("Footer", "word/footer"),
        ("Footnotes", "word/footnotes.xml"),
        ("Endnotes", "word/endnotes.xml"),
        ("Comments", "word/comments.xml"),
    ]
    for label, prefix in prefixes:
        if prefix.endswith(".xml"):
            if prefix in names:
                parts.append((label, prefix))
        else:
            for name in sorted(item for item in names if item.startswith(prefix) and item.endswith(".xml")):
                suffix = Path(name).stem.replace(prefix.rsplit("/", 1)[-1], "")
                parts.append((f"{label} {suffix}".strip(), name))
    return parts


def _docx_relationships(archive: zipfile.ZipFile, part_name: str) -> dict[str, dict[str, str]]:
    parent = str(Path(part_name).parent).replace("\\", "/")
    filename = Path(part_name).name
    rels_path = f"{parent}/_rels/{filename}.rels" if parent != "." else f"_rels/{filename}.rels"
    if rels_path not in archive.namelist():
        return {}
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    try:
        root = ElementTree.fromstring(archive.read(rels_path))
    except Exception:
        return {}
    relationships: dict[str, dict[str, str]] = {}
    for rel in root.findall(f"{rel_ns}Relationship"):
        rel_id = rel.attrib.get("Id", "")
        target = rel.attrib.get("Target", "")
        if not rel_id or not target:
            continue
        relationships[rel_id] = {
            "target": target,
            "type": rel.attrib.get("Type", ""),
            "target_mode": rel.attrib.get("TargetMode", ""),
        }
    return relationships


def _extract_ooxml_docprops(archive: zipfile.ZipFile) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for part_name in ("docProps/core.xml", "docProps/app.xml", "docProps/custom.xml"):
        if part_name not in archive.namelist():
            continue
        try:
            root = ElementTree.fromstring(archive.read(part_name))
        except Exception:
            continue
        if part_name.endswith("custom.xml"):
            for prop in root.iter():
                if _xml_local_name(prop.tag) != "property":
                    continue
                key = str(prop.attrib.get("name") or "").strip()
                value = _clean_extracted_text(" ".join(prop.itertext()))
                if key and value:
                    metadata[f"Custom.{key}"] = value[:1000]
            continue
        for node in root.iter():
            if node is root:
                continue
            key = _xml_local_name(node.tag)
            value = _clean_extracted_text(" ".join(node.itertext()))
            if key and value and key not in metadata:
                metadata[key] = value[:1000]
    return metadata


def _extract_ooxml_docpr_alt_text(root: ElementTree.Element, *, label: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for node in root.iter():
        if _xml_local_name(node.tag) not in {"docPr", "cNvPr"}:
            continue
        title = _clean_extracted_text(str(node.attrib.get("title") or node.attrib.get("name") or ""))
        description = _clean_extracted_text(str(node.attrib.get("descr") or ""))
        if not title and not description:
            continue
        items.append({"label": label, "title": title[:500], "description": description[:1000]})
    return items[:500]


def _extract_xlsx_alt_texts(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    seen_drawings: set[str] = set()
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        relationships = _ooxml_relationships(archive, sheet_path)
        drawing_rel_ids = [
            node.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            for node in sheet_root.iter()
            if _xml_local_name(node.tag) == "drawing"
        ]
        for rel_id in drawing_rel_ids:
            target = relationships.get(rel_id, {}).get("target", "")
            if not target:
                continue
            drawing_path = _resolve_ooxml_target(sheet_path, target)
            if drawing_path in seen_drawings or drawing_path not in archive.namelist():
                continue
            seen_drawings.add(drawing_path)
            try:
                drawing_root = ElementTree.fromstring(archive.read(drawing_path))
            except Exception:
                continue
            items.extend(_extract_ooxml_docpr_alt_text(drawing_root, label=sheet_name))
    if not items:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r"xl/drawings/drawing\d+\.xml", name):
                continue
            try:
                drawing_root = ElementTree.fromstring(archive.read(name))
            except Exception:
                continue
            items.extend(_extract_ooxml_docpr_alt_text(drawing_root, label=Path(name).stem))
    return items[:500]


def _render_ooxml_metadata(metadata: dict[str, str]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in metadata.items() if value)


def _render_ooxml_alt_texts(items: list[dict[str, str]]) -> str:
    lines = []
    for item in items:
        label = item.get("label") or "Media"
        title = item.get("title") or ""
        description = item.get("description") or ""
        parts = [part for part in [title, description] if part]
        if parts:
            lines.append(f"- {label}: {' - '.join(parts)}")
    return "\n".join(lines)


def _metadata_symbol_details(metadata: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {"name": value, "kind": "metadata", "line": 0}
        for value in metadata.values()
        if value
    ]


def _alt_text_symbol_details(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in items:
        for value in (item.get("title"), item.get("description")):
            if value:
                details.append({"name": value, "kind": "alt_text", "line": 0})
    return details


def _metadata_chunk(source_path: str, normalized_path: str, text: str, tags: list[str], evidence_type: str) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:metadata:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="metadata",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=evidence_type,
    )


def _alt_text_chunk(source_path: str, normalized_path: str, text: str, tags: list[str], evidence_type: str) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:alt_text:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="alt_text",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=evidence_type,
    )


def _pptx_comments_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pptx_comments:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="comments",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "comment"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _docx_comments_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:docx_comments:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="comments",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "comment"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _tracked_changes_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:tracked_changes:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="tracked_changes",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "tracked_changes"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _content_controls_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:content_controls:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="content_controls",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "content_controls"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _resolve_ooxml_target(part_name: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    base = posixpath.dirname(part_name)
    return posixpath.normpath(posixpath.join(base, target)).replace("\\", "/")


def _xml_local_name(tag: str) -> str:
    return str(tag).rsplit("}", 1)[-1]


def _extract_docx_hyperlinks(
    root: ElementTree.Element,
    ns: str,
    relationships: dict[str, dict[str, str]],
    *,
    part_label: str,
) -> list[dict[str, str]]:
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    links: list[dict[str, str]] = []
    for node in root.iter(f"{ns}hyperlink"):
        label = " ".join(
            part
            for text_node in node.iter(f"{ns}t")
            for part in "".join(text_node.itertext()).split()
        ).strip()
        label = " ".join(label.split())
        rel_id = node.attrib.get(rel_attr, "")
        anchor = node.attrib.get(f"{ns}anchor", "") or node.attrib.get("anchor", "")
        target = ""
        if rel_id and rel_id in relationships:
            target = relationships[rel_id]["target"]
        elif anchor:
            target = f"#{anchor}"
        if not label and target:
            label = target
        if not target:
            continue
        links.append({"label": label, "target": target, "anchor": anchor, "part": part_label})
    return links[:500]


def _extract_docx_paragraphs(root: ElementTree.Element, ns: str) -> list[str]:
    text_parts: list[str] = []
    for paragraph in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{ns}t")).strip()
        if text:
            text_parts.append(text)
    return text_parts


def _extract_docx_comments(root: ElementTree.Element, ns: str, *, label: str) -> list[dict[str, str]]:
    comments: list[dict[str, str]] = []
    for node in root.iter(f"{ns}comment"):
        texts = [
            child.text
            for child in node.iter()
            if _xml_local_name(child.tag) in {"t", "delText"} and child.text and child.text.strip()
        ]
        text = _clean_extracted_text(" ".join(texts))
        if not text:
            continue
        comments.append(
            {
                "part": label,
                "id": _clean_extracted_text(str(node.attrib.get(f"{ns}id") or node.attrib.get("id") or ""))[:80],
                "author": _clean_extracted_text(str(node.attrib.get(f"{ns}author") or node.attrib.get("author") or ""))[:200],
                "date": _clean_extracted_text(str(node.attrib.get(f"{ns}date") or node.attrib.get("date") or ""))[:120],
                "initials": _clean_extracted_text(str(node.attrib.get(f"{ns}initials") or node.attrib.get("initials") or ""))[:80],
                "text": text[:2_000],
            }
        )
    return comments[:500]


def _extract_docx_tracked_changes(root: ElementTree.Element, ns: str, *, label: str) -> list[dict[str, str]]:
    tracked_tags = {
        "ins": "inserted",
        "del": "deleted",
        "moveFrom": "moved_from",
        "moveTo": "moved_to",
    }
    changes: list[dict[str, str]] = []
    for node in root.iter():
        action = tracked_tags.get(_xml_local_name(node.tag))
        if action is None:
            continue
        texts = []
        for child in node.iter():
            local_name = _xml_local_name(child.tag)
            if local_name in {"t", "delText"} and child.text and child.text.strip():
                texts.append(child.text)
        text = _clean_extracted_text(" ".join(texts))
        if not text:
            continue
        changes.append(
            {
                "part": label,
                "action": action,
                "author": _clean_extracted_text(str(node.attrib.get(f"{ns}author") or node.attrib.get("author") or ""))[:200],
                "date": _clean_extracted_text(str(node.attrib.get(f"{ns}date") or node.attrib.get("date") or ""))[:120],
                "text": text[:2_000],
            }
        )
    return changes[:500]


def _extract_docx_content_controls(root: ElementTree.Element, ns: str, *, label: str) -> list[dict[str, Any]]:
    controls: list[dict[str, Any]] = []
    for sdt in root.iter(f"{ns}sdt"):
        alias = ""
        tag = ""
        control_type = ""
        items: list[str] = []
        for node in sdt.iter():
            local_name = _xml_local_name(node.tag)
            if local_name == "alias":
                alias = _clean_extracted_text(str(node.attrib.get(f"{ns}val") or node.attrib.get("val") or ""))[:500]
            elif local_name == "tag":
                tag = _clean_extracted_text(str(node.attrib.get(f"{ns}val") or node.attrib.get("val") or ""))[:500]
            elif local_name in {"dropDownList", "comboBox", "date", "checkbox", "text", "picture"} and not control_type:
                control_type = local_name
            elif local_name == "listItem":
                display = _clean_extracted_text(str(node.attrib.get(f"{ns}displayText") or node.attrib.get("displayText") or ""))
                value = _clean_extracted_text(str(node.attrib.get(f"{ns}value") or node.attrib.get("value") or ""))
                item = display or value
                if item:
                    items.append(item[:500])
        content_nodes = list(sdt.iter(f"{ns}sdtContent"))
        text_parts: list[str] = []
        for content in content_nodes or [sdt]:
            for node in content.iter():
                local_name = _xml_local_name(node.tag)
                if local_name in {"t", "delText"} and node.text and node.text.strip():
                    text_parts.append(node.text)
        text = _clean_extracted_text(" ".join(text_parts))[:2_000]
        if not any([alias, tag, text, items, control_type]):
            continue
        controls.append(
            {
                "part": label,
                "alias": alias,
                "tag": tag,
                "type": control_type or "content_control",
                "text": text,
                "items": _dedupe(items)[:100],
            }
        )
    return controls[:500]


def _render_docx_comments(comments: list[dict[str, str]]) -> str:
    lines = []
    for item in comments:
        part = item.get("part") or "Comments"
        text = item.get("text") or ""
        meta = []
        if item.get("author"):
            meta.append(str(item.get("author")))
        if item.get("date"):
            meta.append(str(item.get("date")))
        if item.get("id"):
            meta.append(f"id={item.get('id')}")
        meta_text = f" ({', '.join(meta)})" if meta else ""
        lines.append(f"- {part}{meta_text}: {text}")
    return "\n".join(lines)


def _render_docx_tracked_changes(changes: list[dict[str, str]]) -> str:
    lines = []
    for item in changes:
        part = item.get("part") or "Document"
        action = item.get("action") or "changed"
        author = item.get("author") or ""
        date = item.get("date") or ""
        text = item.get("text") or ""
        meta = ", ".join(value for value in [author, date] if value)
        meta_text = f" ({meta})" if meta else ""
        lines.append(f"- {part} {action}{meta_text}: {text}")
    return "\n".join(lines)


def _render_docx_content_controls(controls: list[dict[str, Any]]) -> str:
    lines = []
    for item in controls:
        part = item.get("part") or "Document"
        alias = str(item.get("alias") or "").strip()
        tag = str(item.get("tag") or "").strip()
        control_type = str(item.get("type") or "content_control").strip()
        text = str(item.get("text") or "").strip()
        values = [str(value) for value in item.get("items", []) if str(value).strip()]
        name = alias or tag or control_type
        meta_parts = []
        if tag:
            meta_parts.append(f"tag={tag}")
        if control_type:
            meta_parts.append(f"type={control_type}")
        meta = f" [{'; '.join(meta_parts)}]" if meta_parts else ""
        details = []
        if text:
            details.append(f"Current={text}")
        if values:
            details.append(f"Options={', '.join(values[:30])}")
        suffix = f": {'; '.join(details)}" if details else ""
        lines.append(f"- {part} {name}{meta}{suffix}")
    return "\n".join(lines)


def _docx_comment_symbol_details(comments: list[dict[str, str]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in comments:
        text = item.get("text") or ""
        if text:
            details.append({"name": text, "kind": "comment", "line": 0})
        author = item.get("author") or ""
        if author:
            details.append({"name": author, "kind": "comment_author", "line": 0})
    return details


def _tracked_change_symbol_details(changes: list[dict[str, str]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in changes:
        text = item.get("text") or ""
        if text:
            details.append({"name": text, "kind": "tracked_change", "line": 0})
        author = item.get("author") or ""
        if author:
            details.append({"name": author, "kind": "tracked_change_author", "line": 0})
    return details


def _content_control_symbol_details(controls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in controls:
        alias = str(item.get("alias") or "").strip()
        if alias:
            details.append({"name": alias, "kind": "content_control", "line": 0})
        tag = str(item.get("tag") or "").strip()
        if tag:
            details.append({"name": tag, "kind": "content_control_tag", "line": 0})
        text = str(item.get("text") or "").strip()
        if text:
            details.append({"name": text, "kind": "content_control_value", "line": 0})
        for value in item.get("items", [])[:50]:
            value_text = str(value).strip()
            if value_text:
                details.append({"name": value_text, "kind": "content_control_value", "line": 0})
    return details


def _docx_part_tag(label: str) -> str:
    lowered = label.casefold()
    if "header" in lowered:
        return "header"
    if "footer" in lowered:
        return "footer"
    if "footnote" in lowered:
        return "footnote"
    if "endnote" in lowered:
        return "endnote"
    if "comment" in lowered:
        return "comment"
    return "body"


def _extract_docx_tables(root: ElementTree.Element, ns: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    for table in root.iter(f"{ns}tbl"):
        rows: list[list[str]] = []
        for row in table.findall(f"{ns}tr"):
            values: list[str] = []
            for cell in row.findall(f"{ns}tc"):
                cell_text = " ".join(
                    "".join(node.text or "" for node in paragraph.iter(f"{ns}t")).strip()
                    for paragraph in cell.iter(f"{ns}p")
                ).strip()
                values.append(cell_text)
            if any(value.strip() for value in values):
                rows.append(values)
        if rows:
            tables.append(rows)
    return tables


def _normalize_pptx(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    sections: list[str] = []
    tags = [source_file.suffix.lower().lstrip(".") or "pptx", "pptx", "presentation"]
    link_sections: list[str] = []
    link_details: list[dict[str, Any]] = []
    alt_texts: list[dict[str, str]] = []
    comments: list[dict[str, str]] = []
    metadata: dict[str, str] = {}
    with zipfile.ZipFile(source_file) as archive:
        metadata = _extract_ooxml_docprops(archive)
        if metadata:
            sections.extend(["## Metadata", "", _render_ooxml_metadata(metadata), ""])
            tags.append("metadata")
        slide_parts = _pptx_parts(archive, "ppt/slides/slide")
        notes_parts = _pptx_parts(archive, "ppt/notesSlides/notesSlide")
        for slide_index, part_name in enumerate(slide_parts, start=1):
            root = ElementTree.fromstring(archive.read(part_name))
            alt_texts.extend(_extract_ooxml_docpr_alt_text(root, label=f"Slide {slide_index}"))
            texts = _extract_ooxml_text(root)
            tables = _extract_pptx_tables(root)
            links = _extract_pptx_hyperlinks(root, _ooxml_relationships(archive, part_name), label=f"Slide {slide_index}")
            comments.extend(_extract_pptx_slide_comments(archive, part_name, label=f"Slide {slide_index}"))
            if texts or tables:
                sections.extend([f"## Slide {slide_index}", ""])
                if texts:
                    sections.append("\n".join(texts))
                    sections.append("")
                for table_index, rows in enumerate(tables, start=1):
                    sections.append(f"### Slide {slide_index} Table {table_index}")
                    sections.extend(_table_to_markdown(rows))
                    sections.append("")
            if tables:
                tags.append("table")
            for link in links:
                link_sections.append(f"- Slide {slide_index}: [{link['label']}]({link['target']})")
                link_details.append({"name": link["label"], "kind": "link", "line": 0})
        for notes_index, part_name in enumerate(notes_parts, start=1):
            root = ElementTree.fromstring(archive.read(part_name))
            alt_texts.extend(_extract_ooxml_docpr_alt_text(root, label=f"Notes {notes_index}"))
            texts = _extract_ooxml_text(root)
            links = _extract_pptx_hyperlinks(root, _ooxml_relationships(archive, part_name), label=f"Notes {notes_index}")
            if texts:
                sections.extend([f"## Notes {notes_index}", "", "\n".join(texts), ""])
                tags.append("notes")
            for link in links:
                link_sections.append(f"- Notes {notes_index}: [{link['label']}]({link['target']})")
                link_details.append({"name": link["label"], "kind": "link", "line": 0})
    if slide_parts:
        tags.append(f"slides:{len(slide_parts)}")
    if link_sections:
        sections.extend(["## Links", "", *link_sections])
        tags.append("links")
    if alt_texts:
        sections.extend(["## Media Descriptions", "", _render_ooxml_alt_texts(alt_texts), ""])
        tags.append("alt_text")
    if comments:
        sections.extend(["## Comments", "", _render_pptx_comments(comments), ""])
        tags.append("comment")
    text = "\n".join(sections).strip()
    attributes.summary = _summary(text or "PowerPoint presentation.")
    attributes.tags = _dedupe(tags)
    attributes.symbol_details = _dedupe_symbol_details(
        [
            *attributes.symbol_details,
            *_metadata_symbol_details(metadata),
            *link_details,
            *_alt_text_symbol_details(alt_texts),
            *_pptx_comment_symbol_details(comments),
        ]
    )
    attributes.chunks = []
    if metadata:
        attributes.chunks.append(_metadata_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_metadata(metadata), attributes.tags, EvidenceType.DOC.value))
    if alt_texts:
        attributes.chunks.append(_alt_text_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_alt_texts(alt_texts), attributes.tags, EvidenceType.DOC.value))
    if comments:
        attributes.chunks.append(_pptx_comments_chunk(attributes.source_path, attributes.normalized_path, _render_pptx_comments(comments), attributes.tags))
    attributes.chunks.extend(_chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        text,
        evidence_type=EvidenceType.DOC.value,
        tags=attributes.tags,
    ))
    return f"# {source_file.name}\n\n{text}\n", attributes


def _pptx_parts(archive: zipfile.ZipFile, prefix: str) -> list[str]:
    names = [
        name
        for name in archive.namelist()
        if name.startswith(prefix) and name.endswith(".xml") and not name.endswith(".rels")
    ]

    def key(name: str) -> tuple[int, str]:
        match = re.search(r"(\d+)\.xml$", name)
        return (int(match.group(1)) if match else 0, name)

    return sorted(names, key=key)[:120]


def _extract_pptx_slide_comments(archive: zipfile.ZipFile, slide_part: str, *, label: str) -> list[dict[str, str]]:
    authors = _extract_pptx_comment_authors(archive)
    relationships = _ooxml_relationships(archive, slide_part)
    comment_paths = []
    for rel in relationships.values():
        rel_type = str(rel.get("type") or "").casefold()
        target = str(rel.get("target") or "")
        if "comments" not in rel_type and "comments" not in target.casefold():
            continue
        path = _resolve_ooxml_target(slide_part, target)
        if path in archive.namelist():
            comment_paths.append(path)
    if not comment_paths:
        slide_number = re.search(r"slide(\d+)\.xml$", slide_part)
        if slide_number:
            fallback = f"ppt/comments/comment{slide_number.group(1)}.xml"
            if fallback in archive.namelist():
                comment_paths.append(fallback)
    comments: list[dict[str, str]] = []
    for path in _dedupe(comment_paths):
        comments.extend(_read_pptx_comment_part(archive, path, label=label, authors=authors))
    return comments


def _extract_pptx_comment_authors(archive: zipfile.ZipFile) -> dict[str, str]:
    if "ppt/commentAuthors.xml" not in archive.namelist():
        return {}
    try:
        root = ElementTree.fromstring(archive.read("ppt/commentAuthors.xml"))
    except Exception:
        return {}
    authors: dict[str, str] = {}
    for node in root.iter():
        if _xml_local_name(node.tag) not in {"cmAuthor", "author"}:
            continue
        author_id = str(node.attrib.get("id") or node.attrib.get("authorId") or "").strip()
        name = _clean_extracted_text(str(node.attrib.get("name") or node.attrib.get("userName") or node.attrib.get("initials") or ""))
        if author_id and name:
            authors[author_id] = name
    return authors


def _read_pptx_comment_part(archive: zipfile.ZipFile, path: str, *, label: str, authors: dict[str, str]) -> list[dict[str, str]]:
    try:
        root = ElementTree.fromstring(archive.read(path))
    except Exception:
        return []
    comments: list[dict[str, str]] = []
    for node in root.iter():
        if _xml_local_name(node.tag) not in {"cm", "comment", "threadedComment"}:
            continue
        text = _clean_extracted_text(" ".join(node.itertext()))
        if not text:
            continue
        author_id = str(node.attrib.get("authorId") or node.attrib.get("authorIdLast") or "").strip()
        author = authors.get(author_id, "")
        date = str(node.attrib.get("dt") or node.attrib.get("created") or node.attrib.get("date") or "").strip()
        comments.append(
            {
                "slide": label,
                "author": author,
                "author_id": author_id,
                "date": date,
                "text": text[:2_000],
            }
        )
    return comments[:500]


def _render_pptx_comments(comments: list[dict[str, str]]) -> str:
    lines = []
    for item in comments:
        meta = []
        if item.get("author"):
            meta.append(f"author: {item.get('author')}")
        elif item.get("author_id"):
            meta.append(f"authorId: {item.get('author_id')}")
        if item.get("date"):
            meta.append(f"date: {item.get('date')}")
        meta_text = f" ({'; '.join(meta)})" if meta else ""
        lines.append(f"- {item.get('slide') or 'Slide'}{meta_text}: {item.get('text') or ''}")
    return "\n".join(lines)


def _pptx_comment_symbol_details(comments: list[dict[str, str]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in comments:
        text = item.get("text") or ""
        if text:
            details.append({"name": text, "kind": "comment", "line": 0})
        author = item.get("author") or ""
        if author:
            details.append({"name": author, "kind": "comment_author", "line": 0})
    return details


def _extract_pptx_hyperlinks(
    root: ElementTree.Element,
    relationships: dict[str, dict[str, str]],
    *,
    label: str,
) -> list[dict[str, str]]:
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    links: list[dict[str, str]] = []
    for node in root.iter():
        if not node.tag.endswith("}hlinkClick") and not node.tag.endswith("}hlinkMouseOver"):
            continue
        rel_id = node.attrib.get(rel_attr, "")
        target = relationships.get(rel_id, {}).get("target", "") if rel_id else ""
        tooltip = node.attrib.get("tooltip", "")
        if not target:
            continue
        links.append({"label": tooltip or label or target, "target": target})
    return links[:200]


def _extract_ooxml_text(root: ElementTree.Element) -> list[str]:
    texts: list[str] = []
    for node in root.iter():
        if node.tag.endswith("}t") and node.text and node.text.strip():
            texts.append(node.text.strip())
    return texts


def _extract_pptx_tables(root: ElementTree.Element) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    for table in root.iter():
        if not table.tag.endswith("}tbl"):
            continue
        rows: list[list[str]] = []
        for row in table:
            if not row.tag.endswith("}tr"):
                continue
            values: list[str] = []
            for cell in row:
                if not cell.tag.endswith("}tc"):
                    continue
                cell_text = " ".join(
                    node.text.strip()
                    for node in cell.iter()
                    if node.tag.endswith("}t") and node.text and node.text.strip()
                )
                values.append(cell_text)
            if any(value.strip() for value in values):
                rows.append(values)
        if rows:
            tables.append(rows)
    return tables


def _normalize_xlsx(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    body_rows_text: list[str] = []
    extra_rows_text: list[str] = []
    sheets = _read_xlsx_preview(source_file)
    comments = _read_xlsx_comments(source_file)
    hyperlinks = _read_xlsx_hyperlinks(source_file)
    with zipfile.ZipFile(source_file) as archive:
        metadata = _extract_ooxml_docprops(archive)
        alt_texts = _extract_xlsx_alt_texts(archive)
        workbook_structure = _extract_xlsx_workbook_structure(archive)
        cell_values = _read_xlsx_cell_values(archive)
    if workbook_structure.get("defined_names"):
        _enrich_xlsx_defined_name_values(workbook_structure, sheets, cell_values)
    if metadata:
        extra_rows_text.append("## Metadata")
        extra_rows_text.append("")
        extra_rows_text.append(_render_ooxml_metadata(metadata))
        extra_rows_text.append("")
    for sheet_name, rows in sheets:
        body_rows_text.append(f"## {sheet_name}")
        body_rows_text.extend(_table_to_markdown(rows[:30]))
        body_rows_text.append("")
    if comments:
        body_rows_text.append("## Comments")
        body_rows_text.append("")
        body_rows_text.extend(f"- {item}" for item in comments[:200])
        body_rows_text.append("")
    if hyperlinks:
        body_rows_text.append("## Hyperlinks")
        body_rows_text.append("")
        body_rows_text.extend(
            f"- {item['sheet']} {item['ref']}: [{item['label']}]({item['target']})"
            for item in hyperlinks[:500]
        )
        body_rows_text.append("")
    if alt_texts:
        extra_rows_text.append("## Media Descriptions")
        extra_rows_text.append("")
        extra_rows_text.append(_render_ooxml_alt_texts(alt_texts))
        extra_rows_text.append("")
    if workbook_structure:
        extra_rows_text.append("## Workbook Structure")
        extra_rows_text.append("")
        extra_rows_text.append(_render_xlsx_workbook_structure(workbook_structure))
        extra_rows_text.append("")
    body_text = "\n".join(body_rows_text)
    text = "\n".join([*body_rows_text, *extra_rows_text])
    attributes.summary = _summary(text or "Spreadsheet workbook.")
    attributes.tags = _dedupe(
        [
            source_file.suffix.lower().lstrip(".") or "xlsx",
            "xlsx",
            "spreadsheet",
            *(["metadata"] if metadata else []),
            *(["comment"] if comments else []),
            *(["links"] if hyperlinks else []),
            *(["alt_text"] if alt_texts else []),
            *(["defined_names"] if workbook_structure.get("defined_names") else []),
            *(["tables"] if workbook_structure.get("tables") else []),
            *(["data_validations"] if workbook_structure.get("data_validations") else []),
            *(["pivot_tables"] if workbook_structure.get("pivot_tables") else []),
            *(["charts"] if workbook_structure.get("charts") else []),
            *(["hidden_sheets"] if _xlsx_has_sheet_state(workbook_structure, "hidden") else []),
            *(["very_hidden_sheets"] if _xlsx_has_sheet_state(workbook_structure, "veryHidden") else []),
            *[name for name, _rows in sheets[:6]],
        ]
    )
    metadata_details = _metadata_symbol_details(metadata)
    alt_text_details = _alt_text_symbol_details(alt_texts)
    structure_details = _xlsx_structure_symbol_details(workbook_structure)
    if hyperlinks:
        attributes.symbol_details = _dedupe_symbol_details(
            [
                *attributes.symbol_details,
                *metadata_details,
                *alt_text_details,
                *structure_details,
                *[
                    {
                        "name": item["label"] or item["target"],
                        "kind": "link",
                        "line": 0,
                    }
                    for item in hyperlinks[:200]
                ],
            ]
        )
    elif metadata_details or alt_text_details or structure_details:
        attributes.symbol_details = _dedupe_symbol_details([*attributes.symbol_details, *metadata_details, *alt_text_details, *structure_details])
    attributes.chunks = []
    if metadata:
        attributes.chunks.append(_metadata_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_metadata(metadata), attributes.tags, EvidenceType.DATA.value))
    if alt_texts:
        attributes.chunks.append(_alt_text_chunk(attributes.source_path, attributes.normalized_path, _render_ooxml_alt_texts(alt_texts), attributes.tags, EvidenceType.DATA.value))
    if workbook_structure:
        attributes.chunks.append(_workbook_structure_chunk(attributes.source_path, attributes.normalized_path, _render_xlsx_workbook_structure(workbook_structure), attributes.tags))
    attributes.chunks.extend(_chunk_text(attributes.source_path, attributes.normalized_path, body_text or text, evidence_type=EvidenceType.DATA.value, tags=attributes.tags))
    return f"# {source_file.name}\n\n{text}\n", attributes


def _normalize_xls(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    raw = source_file.read_bytes()
    if raw.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        try:
            sheets = _read_binary_xls_preview(raw)
        except Exception as exc:
            attributes.status = FileStatus.FAILED.value
            attributes.error = str(exc)
            attributes.summary = "Legacy binary XLS extraction failed."
            attributes.tags = _dedupe(["xls", "spreadsheet", "legacy_binary", "text_extraction_failed"])
            return (
                f"# {source_file.name}\n\nLegacy binary XLS extraction failed.\n\nError: {exc}\n",
                attributes,
            )
    else:
        read_result = _read_text_with_metadata(source_file)
        sheets = _read_text_xls_preview(read_result.text)
        if not sheets:
            attributes.status = FileStatus.FAILED.value
            attributes.error = "no tabular content extracted from .xls text payload"
            attributes.summary = "XLS text extraction failed."
            attributes.tags = _dedupe(["xls", "spreadsheet", f"encoding:{read_result.encoding}", "text_extraction_failed"])
            return f"# {source_file.name}\n\nNo tabular content extracted from .xls text payload.\n", attributes
    rows_text = _render_sheet_sections(sheets)
    text = "\n".join(rows_text)
    attributes.summary = _summary(text or "Legacy Excel workbook.")
    attributes.tags = _dedupe(["xls", "spreadsheet", *[name for name, _rows in sheets[:6]]])
    attributes.chunks = _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        text,
        evidence_type=EvidenceType.DATA.value,
        tags=attributes.tags,
    )
    return f"# {source_file.name}\n\n{text}\n", attributes


def _render_sheet_sections(sheets: list[tuple[str, list[list[str]]]]) -> list[str]:
    rows_text: list[str] = []
    for sheet_name, rows in sheets:
        rows_text.append(f"## {sheet_name}")
        rows_text.extend(_table_to_markdown(rows[:30]))
        rows_text.append("")
    return rows_text


def _read_binary_xls_preview(raw: bytes) -> list[tuple[str, list[list[str]]]]:
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError("legacy binary .xls requires xlrd>=2.0.1") from exc
    book = xlrd.open_workbook(file_contents=raw)
    sheets: list[tuple[str, list[list[str]]]] = []
    for sheet in book.sheets()[:20]:
        rows: list[list[str]] = []
        for row_index in range(min(sheet.nrows, 80)):
            values = [_xls_cell_value(sheet.cell(row_index, col_index).value) for col_index in range(sheet.ncols)]
            if any(value.strip() for value in values):
                rows.append(values)
        sheets.append((sheet.name or "Sheet", rows))
    return sheets


def _xls_cell_value(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _read_text_xls_preview(text: str) -> list[tuple[str, list[list[str]]]]:
    stripped = text.lstrip()
    if "urn:schemas-microsoft-com:office:spreadsheet" in stripped or "<Workbook" in stripped:
        sheets = _read_spreadsheetml_preview(stripped)
        if sheets:
            return sheets
    if "<table" in stripped.casefold():
        rows = _HTMLTableParser().parse(stripped)
        if rows:
            return [("HTML Table", rows)]
    delimiter = "\t" if "\t" in text else ","
    rows = _read_delimited_rows(text, delimiter=delimiter)
    return [("Text Table", rows)] if rows else []


def _read_spreadsheetml_preview(text: str) -> list[tuple[str, list[list[str]]]]:
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError:
        return []
    sheets: list[tuple[str, list[list[str]]]] = []
    for worksheet in root.iter():
        if not worksheet.tag.endswith("}Worksheet") and worksheet.tag != "Worksheet":
            continue
        name = worksheet.attrib.get("{urn:schemas-microsoft-com:office:spreadsheet}Name") or worksheet.attrib.get("Name") or "Sheet"
        rows: list[list[str]] = []
        for row in worksheet.iter():
            if not row.tag.endswith("}Row") and row.tag != "Row":
                continue
            values: list[str] = []
            for cell in row:
                if not cell.tag.endswith("}Cell") and cell.tag != "Cell":
                    continue
                values.append(_extract_spreadsheetml_cell_text(cell))
            if any(value.strip() for value in values):
                rows.append(values)
            if len(rows) >= 80:
                break
        if rows:
            sheets.append((name, rows))
    return sheets


def _extract_spreadsheetml_cell_text(cell: ElementTree.Element) -> str:
    values = []
    for node in cell.iter():
        if (node.tag.endswith("}Data") or node.tag == "Data" or node.tag.endswith("}t")) and node.text and node.text.strip():
            values.append(node.text.strip())
    return " ".join(values)


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        self.current_row: list[str] | None = None
        self.current_cell: list[str] | None = None

    def parse(self, text: str) -> list[list[str]]:
        self.feed(text)
        return self.rows[:80]

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "tr":
            self.current_row = []
        elif tag.lower() in {"td", "th"} and self.current_row is not None:
            self.current_cell = []

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"td", "th"} and self.current_row is not None and self.current_cell is not None:
            self.current_row.append(" ".join("".join(self.current_cell).split()))
            self.current_cell = None
        elif tag.lower() == "tr" and self.current_row is not None:
            if any(value.strip() for value in self.current_row):
                self.rows.append(self.current_row)
            self.current_row = None

    def handle_data(self, data: str) -> None:
        if self.current_cell is not None:
            self.current_cell.append(data)


def _normalize_delimited_table(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    suffix = source_file.suffix.lower()
    delimiter = _detect_delimiter(read_result.text, suffix=suffix)
    rows = _read_delimited_rows(read_result.text, delimiter=delimiter)
    width = max((len(row) for row in rows), default=0)
    headers = [_clean_cell(value) for value in rows[0][:24]] if rows else []
    preview_rows = rows[:80]
    table_lines = _table_to_markdown(preview_rows)
    text_lines = [
        f"Rows: {len(rows)}",
        f"Columns: {width}",
    ]
    if headers:
        text_lines.append("Headers: " + ", ".join(headers))
    if table_lines:
        text_lines.extend(["", *table_lines])
    text = "\n".join(text_lines)
    attributes.summary = _summary(text or "Delimited table.")
    attributes.tags = _dedupe(
        [
            suffix.lstrip("."),
            "table",
            "spreadsheet",
            "delimited",
            f"delimiter:{_delimiter_name(delimiter)}",
            f"encoding:{read_result.encoding}",
            f"line_endings:{read_result.line_endings}",
            *headers[:12],
        ]
    )
    attributes.chunks = _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        text,
        evidence_type=EvidenceType.DATA.value,
        tags=attributes.tags,
    )
    body = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        f"Encoding: `{read_result.encoding}`",
        "",
        f"Line endings: `{read_result.line_endings}`",
        "",
        f"Delimiter: `{_delimiter_name(delimiter)}`",
        "",
        f"Rows: `{len(rows)}`",
        "",
        f"Columns: `{width}`",
        "",
        "## Table Preview",
        "",
        *(table_lines or ["[no tabular rows extracted]"]),
        "",
    ]
    return "\n".join(body), attributes


def _normalize_jsonl(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    read_result = _read_text_with_metadata(source_file)
    records, errors = _read_jsonl_records(read_result.text)
    config_keys = _dedupe(
        [
            key
            for record in records[:500]
            if isinstance(record, dict)
            for key in _flatten_config_paths(record)
        ]
    )[:160]
    rendered_records = [_jsonl_record_text(index, record) for index, record in enumerate(records[:500], start=1)]
    searchable_text = "\n\n".join(rendered_records)
    tags = _dedupe(
        [
            source_file.suffix.lower().lstrip("."),
            "jsonl",
            "structured_data",
            f"records:{len(records)}",
            f"encoding:{read_result.encoding}",
            f"line_endings:{read_result.line_endings}",
            *(["partial_parse"] if errors else []),
            *config_keys[:16],
        ]
    )
    chunks: list[Chunk] = []
    for index, record_text in enumerate(rendered_records, start=1):
        chunks.append(
            Chunk(
                chunk_id=stable_id(f"{attributes.source_path}:record:{index}:{record_text[:180]}", prefix="chk_"),
                source_path=attributes.source_path,
                normalized_path=attributes.normalized_path,
                span=f"record:{index}",
                text=record_text,
                summary=_summary(record_text, limit=160),
                tags=tags[:20],
                evidence_type=EvidenceType.DATA.value,
            )
        )
    if not chunks:
        chunks = _chunk_text(
            attributes.source_path,
            attributes.normalized_path,
            read_result.text,
            evidence_type=EvidenceType.DATA.value,
            tags=tags,
        )
    attributes.summary = _summary(searchable_text or f"JSONL file with {len(records)} records.")
    attributes.tags = tags
    attributes.config_keys = config_keys
    attributes.chunks = chunks
    if errors:
        attributes.error = "; ".join(errors[:10])

    body = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        f"Encoding: `{read_result.encoding}`",
        "",
        f"Line endings: `{read_result.line_endings}`",
        "",
        f"Records: `{len(records)}`",
        "",
    ]
    if config_keys:
        body.extend(["## Field Paths", "", ", ".join(f"`{item}`" for item in config_keys[:80]), ""])
    if errors:
        body.extend(["## Parse Warnings", "", *[f"- {item}" for item in errors[:20]], ""])
    body.extend(["## Record Preview", ""])
    if rendered_records:
        for record_text in rendered_records[:80]:
            body.extend(["```json", record_text, "```", ""])
    else:
        body.append("[no JSONL records parsed]")
    return "\n".join(body), attributes


def _read_jsonl_records(text: str, *, max_records: int = 5000) -> tuple[list[Any], list[str]]:
    records: list[Any] = []
    errors: list[str] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            records.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            if len(errors) < 20:
                errors.append(f"L{line_number}: {exc.msg}")
            continue
        if len(records) >= max_records:
            break
    return records, errors


def _jsonl_record_text(index: int, record: Any) -> str:
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2)
    return f"Record {index}\n{payload}"


def _detect_delimiter(text: str, *, suffix: str) -> str:
    if suffix == ".tsv":
        return "\t"
    sample = "\n".join(text.splitlines()[:30])
    if not sample.strip():
        return ","
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
        return dialect.delimiter
    except csv.Error:
        pass
    candidates = [",", ";", "|", "\t"]
    counts = {delimiter: sample.count(delimiter) for delimiter in candidates}
    best = max(candidates, key=lambda item: counts[item])
    return best if counts[best] > 0 else ","


def _delimiter_name(delimiter: str) -> str:
    return {"\t": "tab", ",": "comma", ";": "semicolon", "|": "pipe"}.get(delimiter, delimiter)


def _read_delimited_rows(text: str, *, delimiter: str) -> list[list[str]]:
    reader = csv.reader(StringIO(text), delimiter=delimiter)
    rows: list[list[str]] = []
    for row in reader:
        cleaned = [cell.strip() for cell in row]
        if any(cleaned):
            rows.append(cleaned)
        if len(rows) >= 5000:
            break
    return rows


def _normalize_pdf(
    source_file: Path,
    attributes: Attributes,
    *,
    llm_normalize: bool = False,
    vision_client: ChatClient | None = None,
) -> tuple[str, Attributes]:
    page_texts: list[tuple[int, str]] = []
    pdf_links: list[dict[str, Any]] = []
    pdf_metadata: dict[str, str] = {}
    pdf_outline: list[dict[str, Any]] = []
    pdf_attachments: list[dict[str, Any]] = []
    pdf_form_fields: list[dict[str, str]] = []
    pdf_annotations: list[dict[str, str]] = []
    pdf_tables: list[dict[str, Any]] = []
    error = None
    try:
        import pypdf

        reader = pypdf.PdfReader(str(source_file))
        page_count = len(reader.pages)
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            page_texts.append((page_number, page_text))
        pdf_metadata = _extract_pdf_metadata(reader)
        pdf_outline = _extract_pdf_outline(reader, max_items=300)
        pdf_links = _extract_pdf_annotation_links(reader, max_pages=page_count)
        pdf_annotations = _extract_pdf_text_annotations(reader, max_pages=page_count)
        pdf_attachments = _extract_pdf_attachments(reader, attributes)
        pdf_form_fields = _extract_pdf_form_fields(reader)
    except Exception as exc:
        error = str(exc)
    pdf_tables = _extract_pdf_tables_from_text(page_texts)
    text = "\n\n".join(page_text for _page_number, page_text in page_texts if page_text).strip()
    metadata_text = _render_pdf_metadata(pdf_metadata)
    outline_text = _render_pdf_outline(pdf_outline)
    table_text = _render_pdf_tables(pdf_tables)
    link_text = _render_pdf_links(pdf_links)
    attachment_text = _render_pdf_attachments(pdf_attachments)
    attachment_detail_text = _render_pdf_attachment_details(pdf_attachments)
    form_field_text = _render_pdf_form_fields(pdf_form_fields)
    annotation_text = _render_pdf_text_annotations(pdf_annotations)
    if not any([text, metadata_text, outline_text, table_text, link_text, annotation_text, attachment_text, attachment_detail_text, form_field_text]):
        attributes.tags = _dedupe(["pdf", "document", f"pages:{len(page_texts)}", "text_extraction_failed"])
        if llm_normalize and vision_client is not None:
            rendered_pages = render_pdf_pages(source_file, max_pages=5)
            try:
                if not rendered_pages:
                    raise RuntimeError("PDF page rendering produced no images")
                enrichment = _ask_pdf_pages_llm(vision_client, rendered_pages, attributes)
                _apply_pdf_visual_enrichment(attributes, enrichment, model=getattr(vision_client, "model", "vision"))
                attributes.tags = _dedupe([*attributes.tags, f"rendered_pages:{len(rendered_pages)}"])
            except Exception as exc:
                attributes.status = FileStatus.FAILED.value
                attributes.error = f"{error or 'no PDF text extracted'}; visual fallback failed: {exc}"
                attributes.summary = "PDF text extraction and visual fallback failed."
                attributes.tags = _dedupe([*attributes.tags, "llm_failed"])
            finally:
                if rendered_pages:
                    shutil.rmtree(Path(rendered_pages[0]).parent, ignore_errors=True)
        else:
            attributes.status = FileStatus.PENDING.value
            attributes.error = error or "no PDF text extracted"
            attributes.summary = "PDF visual/text LLM normalization pending."
            attributes.tags = _dedupe([*attributes.tags, "visual_llm_pending"])
    else:
        searchable_text = "\n\n".join(part for part in [metadata_text, outline_text, form_field_text, annotation_text, table_text, text, link_text, attachment_text, attachment_detail_text] if part)
        attributes.summary = _summary(searchable_text)
        attributes.tags = _dedupe(
            [
                "pdf",
                "document",
                *(["metadata"] if pdf_metadata else []),
                *(["outline"] if pdf_outline else []),
                *(["links"] if pdf_links else []),
                *(["annotations"] if pdf_annotations else []),
                *(["attachments"] if pdf_attachments else []),
                *(["form_fields"] if pdf_form_fields else []),
                *(["tables"] if pdf_tables else []),
                f"pages:{len(page_texts)}",
                *[f"pdf:{key.casefold()}" for key in pdf_metadata.keys()],
            ]
        )
        attributes.chunks = [
            _page_chunk(attributes.source_path, attributes.normalized_path, page_number, page_text, attributes.tags)
            for page_number, page_text in page_texts
            if page_text
        ]
        if pdf_metadata:
            attributes.chunks.append(_pdf_metadata_chunk(attributes.source_path, attributes.normalized_path, metadata_text, attributes.tags))
        if pdf_outline:
            attributes.chunks.append(_pdf_outline_chunk(attributes.source_path, attributes.normalized_path, outline_text, attributes.tags))
        if pdf_tables:
            attributes.chunks.append(_pdf_tables_chunk(attributes.source_path, attributes.normalized_path, table_text, attributes.tags))
        if pdf_links:
            attributes.chunks.append(_pdf_links_chunk(attributes.source_path, attributes.normalized_path, link_text, attributes.tags))
        if pdf_annotations:
            attributes.chunks.append(_pdf_annotations_chunk(attributes.source_path, attributes.normalized_path, annotation_text, attributes.tags))
        if pdf_form_fields:
            attributes.chunks.append(_pdf_form_fields_chunk(attributes.source_path, attributes.normalized_path, form_field_text, attributes.tags))
        if pdf_attachments:
            attributes.chunks.append(_pdf_attachments_listing_chunk(attributes.source_path, attributes.normalized_path, attachment_text, attributes.tags))
            for attachment in pdf_attachments:
                attributes.chunks.extend(
                    _pdf_attachment_content_chunks(
                        attributes.source_path,
                        attributes.normalized_path,
                        attachment,
                        attributes.tags,
                    )
                )
        attributes.symbol_details = _dedupe_symbol_details(
            [
                *attributes.symbol_details,
                *[
                    {
                        "name": str(value),
                        "kind": "metadata",
                        "line": 0,
                    }
                    for value in pdf_metadata.values()
                    if value
                ],
                *[
                    {
                        "name": str(item.get("title") or ""),
                        "kind": "outline",
                        "line": int(item.get("page") or 0),
                    }
                    for item in pdf_outline[:200]
                    if item.get("title")
                ],
                *[
                    {
                        "name": str(item.get("label") or item.get("uri") or ""),
                        "kind": "link",
                        "line": 0,
                    }
                    for item in pdf_links[:200]
                ],
                *[
                    {
                        "name": str(item.get("text") or ""),
                        "kind": "annotation",
                        "line": int(item.get("page") or 0),
                    }
                    for item in pdf_annotations[:200]
                    if item.get("text")
                ],
                *[
                    {
                        "name": str(item.get("author") or ""),
                        "kind": "annotation_author",
                        "line": int(item.get("page") or 0),
                    }
                    for item in pdf_annotations[:200]
                    if item.get("author")
                ],
                *[
                    {
                        "name": str(item.get("name") or ""),
                        "kind": "attachment",
                        "line": 0,
                    }
                    for item in pdf_attachments[:200]
                    if item.get("name")
                ],
                *[
                    {
                        "name": str(item.get("name") or ""),
                        "kind": "form_field",
                        "line": 0,
                    }
                    for item in pdf_form_fields[:200]
                    if item.get("name")
                ],
                *[
                    {
                        "name": str(item.get("value") or ""),
                        "kind": "form_field_value",
                        "line": 0,
                    }
                    for item in pdf_form_fields[:200]
                    if item.get("value")
                ],
                *_pdf_table_symbol_details(pdf_tables),
            ]
        )
    page_sections = []
    if pdf_metadata:
        page_sections.extend(["## Metadata", "", metadata_text, ""])
    if pdf_outline:
        page_sections.extend(["## Outline", "", outline_text, ""])
    if pdf_form_fields:
        page_sections.extend(["## Form Fields", "", form_field_text, ""])
    if pdf_tables:
        page_sections.extend(["## Tables", "", table_text, ""])
    for page_number, page_text in page_texts:
        page_sections.extend([f"## Page {page_number}", "", page_text or "[no extractable text]", ""])
    if pdf_links:
        page_sections.extend(["## Links", "", link_text, ""])
    if pdf_annotations:
        page_sections.extend(["## Annotations", "", annotation_text, ""])
    if pdf_attachments:
        page_sections.extend(["## Attachments", "", attachment_text, ""])
        if attachment_detail_text:
            page_sections.extend(["## Attachment Text", "", attachment_detail_text, ""])
    return f"# {source_file.name}\n\n{chr(10).join(page_sections) if page_sections else attributes.error}\n", attributes


def _extract_pdf_metadata(reader: Any) -> dict[str, str]:
    try:
        raw_metadata = reader.metadata or {}
    except Exception:
        return {}
    friendly_keys = {
        "/Title": "Title",
        "/Author": "Author",
        "/Subject": "Subject",
        "/Keywords": "Keywords",
        "/Creator": "Creator",
        "/Producer": "Producer",
        "/CreationDate": "CreationDate",
        "/ModDate": "ModDate",
    }
    metadata: dict[str, str] = {}
    for raw_key, raw_value in dict(raw_metadata).items():
        if raw_value is None:
            continue
        key = friendly_keys.get(str(raw_key), str(raw_key).lstrip("/") or str(raw_key))
        value = re.sub(r"\s+", " ", str(raw_value)).strip()
        if value:
            metadata[key] = value[:1000]
    return metadata


def _extract_pdf_outline(reader: Any, *, max_items: int = 300) -> list[dict[str, Any]]:
    try:
        outline = getattr(reader, "outline", None)
        if outline is None:
            outline = getattr(reader, "outlines", None)
        if callable(outline):
            outline = outline()
    except Exception:
        return []
    items: list[dict[str, Any]] = []

    def visit(node: Any, level: int) -> None:
        if len(items) >= max_items:
            return
        if isinstance(node, (list, tuple)):
            for child in node:
                visit(child, level + 1)
            return
        title = re.sub(r"\s+", " ", str(getattr(node, "title", "") or "")).strip()
        if not title:
            return
        page_number: int | None = None
        try:
            page_number = int(reader.get_destination_page_number(node)) + 1
        except Exception:
            page_number = None
        items.append({"title": title[:500], "page": page_number, "level": max(level, 1)})

    visit(outline, 0)
    return items


def _render_pdf_metadata(metadata: dict[str, str]) -> str:
    return "\n".join(f"- {key}: {value}" for key, value in metadata.items() if value)


def _render_pdf_outline(outline: list[dict[str, Any]]) -> str:
    lines = []
    for item in outline:
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        level = max(int(item.get("level") or 1), 1)
        page = item.get("page")
        prefix = "  " * (level - 1)
        page_text = f" P{page}" if page else ""
        lines.append(f"{prefix}- {title}{page_text}")
    return "\n".join(lines)


def _extract_pdf_tables_from_text(page_texts: list[tuple[int, str]], *, max_tables: int = 200) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    for page_number, page_text in page_texts:
        current: list[list[str]] = []
        for raw_line in page_text.splitlines():
            row = _split_pdf_table_line(raw_line)
            if row:
                current.append(row)
                continue
            _flush_pdf_table_rows(tables, current, page_number, max_tables=max_tables)
            current = []
            if len(tables) >= max_tables:
                return tables
        _flush_pdf_table_rows(tables, current, page_number, max_tables=max_tables)
        if len(tables) >= max_tables:
            return tables
    return tables[:max_tables]


def _split_pdf_table_line(line: str) -> list[str] | None:
    stripped = line.strip()
    if not stripped:
        return None
    if "|" in stripped:
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
    elif "\t" in stripped:
        cells = [cell.strip() for cell in stripped.split("\t")]
    elif re.search(r" {2,}", stripped):
        cells = [cell.strip() for cell in re.split(r" {2,}", stripped)]
    else:
        return None
    cleaned = [_clean_extracted_text(cell) for cell in cells]
    cleaned = [cell for cell in cleaned if cell]
    return cleaned if len(cleaned) >= 2 else None


def _flush_pdf_table_rows(tables: list[dict[str, Any]], rows: list[list[str]], page_number: int, *, max_tables: int) -> None:
    if len(tables) >= max_tables or len(rows) < 2:
        return
    widths: dict[int, int] = {}
    for row in rows:
        widths[len(row)] = widths.get(len(row), 0) + 1
    width = max(widths, key=widths.get)
    normalized_rows = [row[:width] + [""] * max(width - len(row), 0) for row in rows if len(row) >= 2]
    normalized_rows = [row for row in normalized_rows if len(row) == width]
    if len(normalized_rows) < 2 or width < 2:
        return
    tables.append(
        {
            "page": page_number,
            "index": 1 + sum(1 for item in tables if int(item.get("page") or 0) == page_number),
            "rows": normalized_rows[:200],
        }
    )


def _render_pdf_tables(tables: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for item in tables[:200]:
        page = item.get("page") or "?"
        index = item.get("index") or 1
        rows = item.get("rows") or []
        if not rows:
            continue
        parts.append(f"### P{page} Table {index}")
        parts.extend(_table_to_markdown(rows[:80]))
        parts.append("")
    return "\n".join(parts).strip()


def _pdf_table_symbol_details(tables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in tables[:200]:
        rows = item.get("rows") or []
        if not rows:
            continue
        page = int(item.get("page") or 0)
        for header in rows[0][:50]:
            header_text = str(header).strip()
            if header_text:
                details.append({"name": header_text, "kind": "table_column", "line": page})
    return details


def _extract_pdf_annotation_links(reader: Any, *, max_pages: int = 40) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for page_number, page in enumerate(reader.pages[:max_pages], start=1):
        try:
            annotations = page.get("/Annots") or []
        except Exception:
            annotations = []
        for annotation_ref in annotations:
            try:
                annotation = annotation_ref.get_object() if hasattr(annotation_ref, "get_object") else annotation_ref
            except Exception:
                continue
            try:
                action = annotation.get("/A") or {}
                action = action.get_object() if hasattr(action, "get_object") else action
                uri = str(action.get("/URI") or "").strip()
                subtype = str(annotation.get("/Subtype") or "")
                contents = str(annotation.get("/Contents") or "").strip()
            except Exception:
                continue
            if subtype != "/Link" or not uri:
                continue
            label = contents or uri
            links.append({"page": page_number, "label": label, "uri": uri})
    return links[:500]


def _render_pdf_links(links: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- P{item.get('page')}: [{item.get('label') or item.get('uri')}]({item.get('uri')})"
        for item in links
        if item.get("uri")
    )


def _extract_pdf_text_annotations(reader: Any, *, max_pages: int = 40, max_items: int = 500) -> list[dict[str, str]]:
    annotations: list[dict[str, str]] = []
    for page_number, page in enumerate(reader.pages[:max_pages], start=1):
        try:
            raw_annotations = page.get("/Annots") or []
        except Exception:
            raw_annotations = []
        for annotation_ref in raw_annotations:
            if len(annotations) >= max_items:
                return annotations
            try:
                annotation = annotation_ref.get_object() if hasattr(annotation_ref, "get_object") else annotation_ref
            except Exception:
                continue
            if not hasattr(annotation, "get"):
                continue
            subtype = _clean_pdf_annotation_value(annotation.get("/Subtype")).lstrip("/")
            if subtype == "Link":
                continue
            text = _clean_pdf_annotation_value(
                annotation.get("/Contents")
                or annotation.get("/RC")
                or annotation.get("/Subj")
                or annotation.get("/T")
                or ""
            )
            author = _clean_pdf_annotation_value(annotation.get("/T") or "")
            subject = _clean_pdf_annotation_value(annotation.get("/Subj") or "")
            modified = _clean_pdf_annotation_value(annotation.get("/M") or "")
            if not any([text, author, subject]):
                continue
            annotations.append(
                {
                    "page": str(page_number),
                    "subtype": subtype or "Annotation",
                    "text": text[:2_000],
                    "author": author[:300],
                    "subject": subject[:300],
                    "modified": modified[:120],
                }
            )
    return annotations


def _clean_pdf_annotation_value(value: Any) -> str:
    if value is None:
        return ""
    try:
        value = value.get_object() if hasattr(value, "get_object") else value
    except Exception:
        pass
    if isinstance(value, (list, tuple)):
        text = ", ".join(_clean_pdf_annotation_value(item) for item in value)
    else:
        text = str(value)
    return _clean_extracted_text(text)


def _render_pdf_text_annotations(annotations: list[dict[str, str]]) -> str:
    lines = []
    for item in annotations:
        page = item.get("page") or "?"
        subtype = item.get("subtype") or "Annotation"
        text = item.get("text") or ""
        suffix = []
        if item.get("author"):
            suffix.append(f"author: {item.get('author')}")
        if item.get("subject"):
            suffix.append(f"subject: {item.get('subject')}")
        if item.get("modified"):
            suffix.append(f"modified: {item.get('modified')}")
        suffix_text = f" ({'; '.join(suffix)})" if suffix else ""
        lines.append(f"- P{page} {subtype}{suffix_text}: {text}")
    return "\n".join(lines)


def _extract_pdf_form_fields(reader: Any, *, max_items: int = 500) -> list[dict[str, str]]:
    try:
        raw_fields = reader.get_fields() or {}
    except Exception:
        return []
    try:
        field_items = list(dict(raw_fields).items())
    except Exception:
        return []
    fields: list[dict[str, str]] = []
    for raw_name, raw_field in field_items:
        if len(fields) >= max_items:
            break
        field = raw_field.get_object() if hasattr(raw_field, "get_object") else raw_field
        if not hasattr(field, "get"):
            field = {}
        try:
            name = _clean_pdf_form_value(field.get("/T") or raw_name)
            value = _clean_pdf_form_value(field.get("/V") or field.get("/DV") or "")
            tooltip = _clean_pdf_form_value(field.get("/TU") or "")
            field_type = _clean_pdf_form_value(field.get("/FT") or "")
        except Exception:
            name = _clean_pdf_form_value(raw_name)
            value = ""
            tooltip = ""
            field_type = ""
        if not any([name, value, tooltip, field_type]):
            continue
        fields.append(
            {
                "name": name[:500],
                "value": value[:2_000],
                "tooltip": tooltip[:500],
                "field_type": field_type.lstrip("/")[:80],
            }
        )
    return fields


def _clean_pdf_form_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        text = ", ".join(_clean_pdf_form_value(item) for item in value)
    else:
        text = str(value)
    return _clean_extracted_text(text).lstrip("/")


def _render_pdf_form_fields(fields: list[dict[str, str]]) -> str:
    lines = []
    for item in fields:
        name = str(item.get("name") or "field").strip()
        value = str(item.get("value") or "").strip()
        tooltip = str(item.get("tooltip") or "").strip()
        field_type = str(item.get("field_type") or "").strip()
        suffix = []
        if tooltip:
            suffix.append(f"tooltip: {tooltip}")
        if field_type:
            suffix.append(f"type: {field_type}")
        detail = f" ({'; '.join(suffix)})" if suffix else ""
        lines.append(f"- {name}: {value or '[empty]'}{detail}")
    return "\n".join(lines)


def _extract_pdf_attachments(reader: Any, attributes: Attributes, *, max_items: int = 40, max_bytes: int = 2_000_000) -> list[dict[str, Any]]:
    try:
        attachments = reader.attachments
    except Exception:
        return []
    try:
        attachment_items = list(attachments.items())
    except Exception:
        return []
    items: list[dict[str, Any]] = []
    for raw_name, values in attachment_items:
        name = _safe_archive_member_name(str(raw_name)) or Path(str(raw_name)).name or "attachment"
        if isinstance(values, (bytes, bytearray)):
            blobs = [bytes(values)]
        elif isinstance(values, list):
            blobs = [bytes(value) for value in values if isinstance(value, (bytes, bytearray))]
        else:
            continue
        for index, raw in enumerate(blobs, start=1):
            if len(items) >= max_items:
                return items
            attachment_name = name if len(blobs) == 1 else f"{name}#{index}"
            item: dict[str, Any] = {
                "name": attachment_name,
                "size": len(raw),
                "evidence_type": EvidenceType.GENERIC.value,
                "tags": ["pdf", "attachment", f"attachment:{attachment_name}"],
            }
            suffix = _archive_suffix(name)
            if len(raw) <= max_bytes:
                if suffix in JSONL_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS | HTML_EXTENSIONS | NOTEBOOK_EXTENSIONS | DOC_EXTENSIONS | SHEET_EXTENSIONS:
                    try:
                        markdown, entry_attributes = _normalize_embedded_archive_entry(
                            raw,
                            inner_path=name,
                            outer_attributes=attributes,
                            depth=0,
                        )
                        item.update(
                            {
                                "text": markdown,
                                "summary": entry_attributes.summary,
                                "evidence_type": entry_attributes.chunks[0].evidence_type if entry_attributes.chunks else EvidenceType.DOC.value,
                                "tags": _dedupe([*item["tags"], *entry_attributes.tags])[:20],
                            }
                        )
                    except Exception as exc:
                        item["error"] = str(exc)[:300]
                elif suffix in TEXT_EXTENSIONS or _looks_like_text_bytes(raw):
                    decoded = _decode_text_bytes(raw)
                    text = decoded.text.strip()
                    if text:
                        item.update(
                            {
                                "text": text,
                                "encoding": decoded.encoding,
                                "evidence_type": _evidence_type_for_path(name, suffix),
                                "tags": _dedupe([*item["tags"], suffix.lstrip(".") or "text", f"encoding:{decoded.encoding}"])[:20],
                            }
                        )
            items.append(item)
    return items


def _looks_like_text_bytes(raw: bytes) -> bool:
    if not raw:
        return False
    sample = raw[:4096]
    if b"\x00" in sample and not (_looks_like_utf16le(sample) or _looks_like_utf16be(sample)):
        return False
    printable = sum(1 for byte in sample if byte in {9, 10, 13} or 32 <= byte <= 126 or byte >= 128)
    return printable / max(len(sample), 1) >= 0.85


def _render_pdf_attachments(attachments: list[dict[str, Any]]) -> str:
    lines = []
    for item in attachments:
        name = str(item.get("name") or "attachment")
        size = int(item.get("size") or 0)
        evidence_type = str(item.get("evidence_type") or EvidenceType.GENERIC.value)
        line = f"- {name} ({size} bytes, {evidence_type})"
        if item.get("error"):
            line += f": extraction failed: {item['error']}"
        lines.append(line)
    return "\n".join(lines)


def _render_pdf_attachment_details(attachments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in attachments:
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        name = str(item.get("name") or "attachment")
        lines.extend([f"### {name}", "", text, ""])
    return "\n".join(lines).strip()


def _pdf_attachments_listing_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_attachments:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="attachments",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "attachments"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _pdf_attachment_content_chunks(source_path: str, normalized_path: str, attachment: dict[str, Any], tags: list[str]) -> list[Chunk]:
    text = str(attachment.get("text") or "").strip()
    if not text:
        return []
    name = str(attachment.get("name") or "attachment")
    attachment_tags = _dedupe([*tags, *_string_list(attachment.get("tags")), "attachment", f"attachment:{name}"])[:20]
    return _archive_entry_chunks(
        source_path,
        normalized_path,
        f"attachment:{name}",
        text,
        evidence_type=str(attachment.get("evidence_type") or EvidenceType.DOC.value),
        tags=attachment_tags,
    )


def _pdf_form_fields_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_form_fields:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="form_fields",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "form_fields"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _pdf_links_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_links:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="links",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _pdf_tables_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_tables:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="tables",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "tables"])[:20],
        evidence_type=EvidenceType.DATA.value,
    )


def _pdf_annotations_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_annotations:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="annotations",
        text=text,
        summary=_summary(text, limit=160),
        tags=_dedupe([*tags, "annotations"])[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _pdf_metadata_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_metadata:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="metadata",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _pdf_outline_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:pdf_outline:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="outline",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def _page_chunk(source_path: str, normalized_path: str, page_number: int, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:P{page_number}:{text[:120]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span=f"P{page_number}",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=EvidenceType.DOC.value,
    )


def render_pdf_pages(source_file: Path, *, max_pages: int = 5) -> list[str]:
    temp_dir = Path(tempfile.mkdtemp(prefix="agent_kb_pdf_pages_"))
    document = None
    try:
        import pypdfium2

        document = pypdfium2.PdfDocument(str(source_file))
        page_count = min(len(document), max_pages)
        rendered: list[str] = []
        for index in range(page_count):
            page = document[index]
            try:
                bitmap = page.render(scale=1.5)
                image = bitmap.to_pil()
                out_path = temp_dir / f"page_{index + 1:03d}.png"
                image.save(out_path)
            finally:
                close = getattr(page, "close", None)
                if callable(close):
                    close()
            rendered.append(str(out_path))
        return rendered
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return []
    finally:
        close = getattr(document, "close", None)
        if callable(close):
            close()


def _normalize_zip(source_file: Path, attributes: Attributes, *, depth: int = 0) -> tuple[str, Attributes]:
    entries: list[zipfile.ZipInfo] = []
    chunks: list[Chunk] = []
    symbols: list[str] = []
    imports: list[str] = []
    config_keys: list[str] = []
    symbol_details: list[dict[str, Any]] = []
    archive_tags: list[str] = []
    extraction_errors: list[str] = []
    markdown_sections = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        "## Archive Entries",
        "",
    ]
    total_read = 0
    readable_count = 0
    with zipfile.ZipFile(source_file) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            inner_path = _safe_archive_member_name(info.filename)
            if not inner_path:
                continue
            entries.append(info)
            markdown_sections.append(f"- `{inner_path}` ({info.file_size} bytes)")
        markdown_sections.extend(["", "## Extracted Text", ""])
        for info in entries[:120]:
            inner_path = _safe_archive_member_name(info.filename)
            if not inner_path:
                continue
            suffix = _archive_suffix(inner_path)
            max_entry_bytes = 5_000_000 if suffix in ARCHIVE_EMBEDDED_EXTENSIONS else 512_000
            if info.file_size > max_entry_bytes or total_read > 20_000_000:
                continue
            raw = archive.read(info)
            total_read += len(raw)
            if suffix in (JSONL_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS):
                try:
                    entry_markdown, entry_attributes = _normalize_embedded_archive_entry(
                        raw,
                        inner_path=inner_path,
                        outer_attributes=attributes,
                        depth=depth,
                    )
                except Exception as exc:
                    extraction_errors.append(f"{inner_path}: {exc}")
                    continue
                readable_count += 1
                archive_tags.extend(entry_attributes.tags)
                config_keys.extend(entry_attributes.config_keys)
                chunks.extend(
                    _archive_embedded_chunks(
                        attributes.source_path,
                        attributes.normalized_path,
                        inner_path,
                        entry_attributes.chunks,
                    )
                )
                markdown_sections.extend(
                    [
                        f"### {inner_path}",
                        "",
                        f"Embedded type: `{suffix.lstrip('.') or 'file'}`",
                        "",
                        entry_markdown,
                        "",
                    ]
                )
            elif suffix in (TEXT_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS) and suffix not in HTML_EXTENSIONS:
                text_result = _decode_text_bytes(raw)
                text = text_result.text.strip()
                if not text:
                    continue
                readable_count += 1
                entry_tags = _dedupe(["zip", "archive", suffix.lstrip(".") or "file", Path(inner_path).name, f"entry:{inner_path}"])
                entry_evidence = _evidence_type_for_path(inner_path, suffix)
                chunks.extend(
                    _archive_entry_chunks(
                        attributes.source_path,
                        attributes.normalized_path,
                        inner_path,
                        text,
                        evidence_type=entry_evidence,
                        tags=entry_tags,
                    )
                )
                symbols.extend(_extract_symbols(text, suffix))
                imports.extend(_extract_imports(text, suffix))
                config_keys.extend(_extract_config_keys(text, suffix))
                for item in _extract_symbol_details(text, suffix):
                    copied = dict(item)
                    copied["entry"] = inner_path
                    symbol_details.append(copied)
                markdown_sections.extend(
                    [
                        f"### {inner_path}",
                        "",
                        f"Encoding: `{text_result.encoding}`",
                        "",
                        "```text",
                        text,
                        "```",
                        "",
                    ]
                )
            elif suffix in ARCHIVE_EMBEDDED_EXTENSIONS and (suffix not in ARCHIVE_EXTENSIONS or depth < MAX_ARCHIVE_EMBEDDED_DEPTH):
                try:
                    entry_markdown, entry_attributes = _normalize_embedded_archive_entry(
                        raw,
                        inner_path=inner_path,
                        outer_attributes=attributes,
                        depth=depth,
                    )
                except Exception as exc:
                    extraction_errors.append(f"{inner_path}: {exc}")
                    continue
                readable_count += 1
                archive_tags.extend(entry_attributes.tags)
                symbols.extend(entry_attributes.symbols)
                imports.extend(entry_attributes.imports)
                config_keys.extend(entry_attributes.config_keys)
                for item in entry_attributes.symbol_details:
                    copied = dict(item)
                    copied["entry"] = inner_path
                    symbol_details.append(copied)
                chunks.extend(
                    _archive_embedded_chunks(
                        attributes.source_path,
                        attributes.normalized_path,
                        inner_path,
                        entry_attributes.chunks,
                    )
                )
                markdown_sections.extend(
                    [
                        f"### {inner_path}",
                        "",
                        f"Embedded type: `{suffix.lstrip('.') or 'file'}`",
                        "",
                        entry_markdown,
                        "",
                    ]
                )
    attributes.summary = f"ZIP archive with {len(entries)} files; extracted text from {readable_count} entries."
    attributes.tags = _dedupe(["zip", "archive", f"entries:{len(entries)}", f"readable:{readable_count}", *archive_tags[:16], *config_keys[:8], *symbols[:8]])
    attributes.symbols = _dedupe(symbols)[:80]
    attributes.imports = _dedupe(imports)[:80]
    attributes.config_keys = _dedupe(config_keys)[:100]
    attributes.symbol_details = symbol_details[:160]
    if extraction_errors:
        attributes.error = "; ".join(extraction_errors[:10])
        attributes.tags = _dedupe([*attributes.tags, "partial_extraction"])
    attributes.chunks = chunks or _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        "\n".join(markdown_sections),
        evidence_type=EvidenceType.GENERIC.value,
        tags=["zip", "archive", "listing"],
    )
    return "\n".join(markdown_sections), attributes


def _normalize_tar(source_file: Path, attributes: Attributes, *, depth: int = 0) -> tuple[str, Attributes]:
    chunks: list[Chunk] = []
    symbols: list[str] = []
    imports: list[str] = []
    config_keys: list[str] = []
    symbol_details: list[dict[str, Any]] = []
    archive_tags: list[str] = []
    extraction_errors: list[str] = []
    markdown_sections = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        "## Archive Entries",
        "",
    ]
    total_read = 0
    readable_count = 0
    entries: list[tarfile.TarInfo] = []
    with tarfile.open(source_file, mode="r:*") as archive:
        for info in archive.getmembers():
            if not info.isfile():
                continue
            inner_path = _safe_archive_member_name(info.name)
            if not inner_path:
                continue
            entries.append(info)
            markdown_sections.append(f"- `{inner_path}` ({info.size} bytes)")
        markdown_sections.extend(["", "## Extracted Text", ""])
        for info in entries[:120]:
            inner_path = _safe_archive_member_name(info.name)
            if not inner_path:
                continue
            suffix = _archive_suffix(inner_path)
            max_entry_bytes = 5_000_000 if suffix in ARCHIVE_EMBEDDED_EXTENSIONS else 512_000
            if info.size > max_entry_bytes or total_read > 20_000_000:
                continue
            handle = archive.extractfile(info)
            if handle is None:
                continue
            raw = handle.read()
            total_read += len(raw)
            if suffix in (JSONL_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS):
                try:
                    entry_markdown, entry_attributes = _normalize_embedded_archive_entry(
                        raw,
                        inner_path=inner_path,
                        outer_attributes=attributes,
                        depth=depth,
                    )
                except Exception as exc:
                    extraction_errors.append(f"{inner_path}: {exc}")
                    continue
                readable_count += 1
                archive_tags.extend(entry_attributes.tags)
                config_keys.extend(entry_attributes.config_keys)
                chunks.extend(_archive_embedded_chunks(attributes.source_path, attributes.normalized_path, inner_path, entry_attributes.chunks))
                markdown_sections.extend([f"### {inner_path}", "", f"Embedded type: `{suffix.lstrip('.') or 'file'}`", "", entry_markdown, ""])
            elif suffix in (TEXT_EXTENSIONS | DELIMITED_TABLE_EXTENSIONS) and suffix not in HTML_EXTENSIONS:
                text_result = _decode_text_bytes(raw)
                text = text_result.text.strip()
                if not text:
                    continue
                readable_count += 1
                entry_tags = _dedupe(["tar", "archive", suffix.lstrip(".") or "file", Path(inner_path).name, f"entry:{inner_path}"])
                entry_evidence = _evidence_type_for_path(inner_path, suffix)
                chunks.extend(
                    _archive_entry_chunks(
                        attributes.source_path,
                        attributes.normalized_path,
                        inner_path,
                        text,
                        evidence_type=entry_evidence,
                        tags=entry_tags,
                    )
                )
                symbols.extend(_extract_symbols(text, suffix))
                imports.extend(_extract_imports(text, suffix))
                config_keys.extend(_extract_config_keys(text, suffix))
                for item in _extract_symbol_details(text, suffix):
                    copied = dict(item)
                    copied["entry"] = inner_path
                    symbol_details.append(copied)
                markdown_sections.extend([f"### {inner_path}", "", f"Encoding: `{text_result.encoding}`", "", "```text", text, "```", ""])
            elif suffix in ARCHIVE_EMBEDDED_EXTENSIONS and (suffix not in ARCHIVE_EXTENSIONS or depth < MAX_ARCHIVE_EMBEDDED_DEPTH):
                try:
                    entry_markdown, entry_attributes = _normalize_embedded_archive_entry(
                        raw,
                        inner_path=inner_path,
                        outer_attributes=attributes,
                        depth=depth,
                    )
                except Exception as exc:
                    extraction_errors.append(f"{inner_path}: {exc}")
                    continue
                readable_count += 1
                archive_tags.extend(entry_attributes.tags)
                symbols.extend(entry_attributes.symbols)
                imports.extend(entry_attributes.imports)
                config_keys.extend(entry_attributes.config_keys)
                for item in entry_attributes.symbol_details:
                    copied = dict(item)
                    copied["entry"] = inner_path
                    symbol_details.append(copied)
                chunks.extend(_archive_embedded_chunks(attributes.source_path, attributes.normalized_path, inner_path, entry_attributes.chunks))
                markdown_sections.extend([f"### {inner_path}", "", f"Embedded type: `{suffix.lstrip('.') or 'file'}`", "", entry_markdown, ""])
    attributes.summary = f"TAR archive with {len(entries)} files; extracted text from {readable_count} entries."
    attributes.tags = _dedupe(["tar", "archive", f"entries:{len(entries)}", f"readable:{readable_count}", *archive_tags[:16], *config_keys[:8], *symbols[:8]])
    attributes.symbols = _dedupe(symbols)[:80]
    attributes.imports = _dedupe(imports)[:80]
    attributes.config_keys = _dedupe(config_keys)[:100]
    attributes.symbol_details = symbol_details[:160]
    if extraction_errors:
        attributes.error = "; ".join(extraction_errors[:10])
        attributes.tags = _dedupe([*attributes.tags, "partial_extraction"])
    attributes.chunks = chunks or _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        "\n".join(markdown_sections),
        evidence_type=EvidenceType.GENERIC.value,
        tags=["tar", "archive", "listing"],
    )
    return "\n".join(markdown_sections), attributes


def _normalize_embedded_archive_entry(
    raw: bytes,
    *,
    inner_path: str,
    outer_attributes: Attributes,
    depth: int,
) -> tuple[str, Attributes]:
    suffix = _archive_suffix(inner_path)
    with tempfile.TemporaryDirectory(prefix="agent_kb_archive_entry_") as tmp:
        temp_path = Path(tmp) / f"entry{suffix or '.bin'}"
        temp_path.write_bytes(raw)
        entry_attributes = Attributes(
            source_path=inner_path,
            normalized_path=outer_attributes.normalized_path,
            file_type=suffix.lstrip("."),
        )
        if suffix in WORD_OOXML_EXTENSIONS:
            markdown, entry_attributes = _normalize_docx(temp_path, entry_attributes)
        elif suffix == ".doc":
            markdown, entry_attributes = _normalize_legacy_doc(temp_path, entry_attributes)
        elif suffix == ".rtf":
            markdown, entry_attributes = _normalize_rtf(temp_path, entry_attributes)
        elif suffix in PRESENTATION_OOXML_EXTENSIONS:
            markdown, entry_attributes = _normalize_pptx(temp_path, entry_attributes)
        elif suffix == ".pdf":
            markdown, entry_attributes = _normalize_pdf(temp_path, entry_attributes)
        elif suffix == ".xls":
            markdown, entry_attributes = _normalize_xls(temp_path, entry_attributes)
        elif suffix in SPREADSHEET_OOXML_EXTENSIONS:
            markdown, entry_attributes = _normalize_xlsx(temp_path, entry_attributes)
        elif suffix in DELIMITED_TABLE_EXTENSIONS:
            markdown, entry_attributes = _normalize_delimited_table(temp_path, entry_attributes)
        elif suffix in NOTEBOOK_EXTENSIONS:
            markdown, entry_attributes = _normalize_ipynb(temp_path, entry_attributes)
        elif suffix in SUBTITLE_EXTENSIONS:
            markdown, entry_attributes = _normalize_subtitle(temp_path, entry_attributes)
        elif suffix in JSONL_EXTENSIONS:
            markdown, entry_attributes = _normalize_jsonl(temp_path, entry_attributes)
        elif suffix in HTML_EXTENSIONS:
            markdown, entry_attributes = _normalize_html(temp_path, entry_attributes)
        elif suffix == ".zip":
            markdown, entry_attributes = _normalize_zip(temp_path, entry_attributes, depth=depth + 1)
        elif suffix in {".tar", ".tar.gz", ".tgz"}:
            markdown, entry_attributes = _normalize_tar(temp_path, entry_attributes, depth=depth + 1)
        else:
            raise ValueError(f"unsupported embedded archive entry: {inner_path}")
    entry_attributes.tags = _dedupe(["archive_embedded", "zip_embedded", f"entry:{inner_path}", *entry_attributes.tags])
    return markdown, entry_attributes


def _archive_embedded_chunks(
    source_path: str,
    normalized_path: str,
    entry_path: str,
    inner_chunks: list[Chunk],
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for chunk in inner_chunks:
        span = f"{entry_path}:{chunk.span}" if chunk.span else entry_path
        text = f"Archive entry: {entry_path}\n\n{chunk.text}"
        chunks.append(
            Chunk(
                chunk_id=stable_id(f"{source_path}:{span}:{text[:240]}", prefix="chk_"),
                source_path=source_path,
                normalized_path=normalized_path,
                span=span,
                text=text,
                summary=chunk.summary or _summary(chunk.text, limit=160),
                tags=_dedupe(["zip", "archive", "embedded", f"entry:{entry_path}", *chunk.tags])[:20],
                evidence_type=chunk.evidence_type,
            )
        )
    return chunks


def _safe_archive_member_name(name: str) -> str:
    normalized = name.replace("\\", "/").lstrip("/")
    parts = [part for part in normalized.split("/") if part not in {"", "."}]
    if not parts or any(part == ".." for part in parts):
        return ""
    return "/".join(parts)


def _archive_suffix(name: str) -> str:
    lowered = str(name).casefold()
    for suffix in (".tar.gz", ".tgz"):
        if lowered.endswith(suffix):
            return suffix
    return Path(lowered).suffix


def _decode_text_bytes(raw: bytes) -> TextReadResult:
    sample = raw[:4096]
    if sample.startswith(b"\xff\xfe"):
        encoding = "utf-16le"
    elif sample.startswith(b"\xfe\xff"):
        encoding = "utf-16be"
    elif sample.startswith(b"\xef\xbb\xbf"):
        encoding = "utf-8-sig"
    elif _looks_like_utf16le(sample):
        encoding = "utf-16le"
    elif _looks_like_utf16be(sample):
        encoding = "utf-16be"
    else:
        encoding = "utf-8"
    try:
        text = raw.decode(encoding, errors="strict")
    except UnicodeDecodeError:
        try:
            encoding = "gb18030"
            text = raw.decode(encoding, errors="strict")
        except UnicodeDecodeError:
            encoding = "utf-8"
            text = raw.decode(encoding, errors="replace")
    return TextReadResult(text=text.replace("\r\n", "\n"), encoding=encoding, line_endings=_detect_line_endings(text[:4096]))


def _archive_entry_chunks(
    source_path: str,
    normalized_path: str,
    entry_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    max_chars: int = 2400,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    lines = text.splitlines()
    buffer: list[str] = []
    start_line = 1
    for index, line in enumerate(lines, start=1):
        if not buffer:
            start_line = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(_archive_chunk(source_path, normalized_path, entry_path, start_line, index, chunk_text, evidence_type, tags))
            buffer = []
    if buffer:
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(_archive_chunk(source_path, normalized_path, entry_path, start_line, len(lines), chunk_text, evidence_type, tags))
    return chunks


def _archive_chunk(
    source_path: str,
    normalized_path: str,
    entry_path: str,
    start_line: int,
    end_line: int,
    text: str,
    evidence_type: str,
    tags: list[str],
) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:{entry_path}:{start_line}:{end_line}:{text}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span=f"{entry_path}:L{start_line}-L{end_line}",
        text=f"Archive entry: {entry_path}\n\n{text}",
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=evidence_type,
    )


def extract_video_frames(
    source_file: Path,
    *,
    interval_seconds: int = 5,
    max_frames: int = 60,
    max_duration_seconds: int = 600,
) -> list[str]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return []
    interval_seconds = max(1, interval_seconds)
    max_frames = max(1, min(max_frames, 240))
    max_duration_seconds = max(interval_seconds, max_duration_seconds)
    temp_dir = Path(tempfile.mkdtemp(prefix="search_agent_frames_"))
    pattern = temp_dir / "frame_%04d.jpg"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-t",
        str(max_duration_seconds),
        "-i",
        str(source_file),
        "-vf",
        f"fps=1/{interval_seconds},scale='min(1024,iw)':-1",
        "-frames:v",
        str(max_frames),
        str(pattern),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return []
    frames = sorted(str(path) for path in temp_dir.glob("frame_*.jpg"))
    if not frames:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return frames


def _ask_media_llm(client: ChatClient, source_file: Path, attributes: Attributes, *, media_kind: str) -> dict:
    prompt = _media_prompt(attributes, media_kind)
    response = client.chat(
        [
            {"role": "system", "content": "Return strict JSON for a searchable mixed-file knowledge base. Answer in Chinese."},
            {"role": "user", "content": [{"type": "text", "text": prompt}, image_content_part(source_file)]},
        ],
        max_tokens=1400,
        temperature=0.1,
    )
    return _parse_json_object(response)


def _ask_video_llm(client: ChatClient, frames: list[str], attributes: Attributes, options: SyncOptions) -> dict:
    content = [{"type": "text", "text": _media_prompt(attributes, "video")}]
    for index, frame in enumerate(frames):
        seconds = index * options.video_sample_interval_seconds
        content.append({"type": "text", "text": f"Frame at approximately {seconds}s"})
        content.append(image_content_part(frame))
    response = client.chat(
        [
            {"role": "system", "content": "Analyze sampled video frames. Return strict JSON only. Answer in Chinese."},
            {"role": "user", "content": content},
        ],
        max_tokens=1800,
        temperature=0.1,
    )
    data = _parse_json_object(response)
    frame_records = [{"time": f"{index * options.video_sample_interval_seconds}s", "path": Path(frame).name} for index, frame in enumerate(frames)]
    data.setdefault("frames", frame_records)
    data.setdefault(
        "segments",
        [
            {
                "time": item["time"],
                "description": f"视频在约 {item['time']} 的抽样帧，帧文件 {item['path']} 已送入视觉归一化。",
            }
            for item in frame_records
        ],
    )
    return data


def _ask_pdf_pages_llm(client: ChatClient, page_images: list[str], attributes: Attributes) -> dict:
    content = [{"type": "text", "text": _media_prompt(attributes, "pdf_scanned_pages")}]
    for index, page in enumerate(page_images, start=1):
        content.append({"type": "text", "text": f"PDF page {index}"})
        content.append(image_content_part(page, detail="low"))
    response = client.chat(
        [
            {"role": "system", "content": "Analyze rendered PDF pages for OCR and layout. Return strict JSON only. Answer in Chinese."},
            {"role": "user", "content": content},
        ],
        max_tokens=1800,
        temperature=0.1,
    )
    data = _parse_json_object(response)
    data.setdefault(
        "segments",
        [
            {
                "time": f"P{index}",
                "description": f"PDF page {index} was rendered for visual/OCR normalization.",
            }
            for index, _page in enumerate(page_images, start=1)
        ],
    )
    return data


def _media_prompt(attributes: Attributes, media_kind: str) -> str:
    return json.dumps(
        {
            "task": "Normalize this media into searchable evidence. Return strict JSON.",
            "schema": {
                "summary": "Chinese <= 180 chars",
                "description": "Detailed Chinese visible description",
                "ocr": "OCR or visible on-screen text",
                "tags": ["5-15 short tags"],
                "objects": ["visible objects/components"],
                "visible_text": ["important labels/text"],
                "segments": [{"time": "approx time or frame order", "description": "Chinese description"}],
                "inferences": ["cautious inferences, clearly not direct facts"],
            },
            "media_kind": media_kind,
            "source_path": attributes.source_path,
            "file_type": attributes.file_type,
        },
        ensure_ascii=False,
    )


def _apply_pdf_visual_enrichment(attributes: Attributes, enrichment: dict, *, model: str) -> None:
    attributes.status = FileStatus.ACTIVE.value
    attributes.summary = str(enrichment.get("summary") or "PDF visual normalization.").strip()[:240]
    attributes.ocr = str(enrichment.get("ocr") or "").strip()
    attributes.objects = _string_list(enrichment.get("objects"))
    attributes.visible_text = _string_list(enrichment.get("visible_text"))
    attributes.segments = enrichment.get("segments", []) if isinstance(enrichment.get("segments"), list) else []
    attributes.inferences = _string_list(enrichment.get("inferences"))
    attributes.tags = _dedupe(["llm_normalized", "visual_pdf", *attributes.tags, *_string_list(enrichment.get("tags")), *attributes.objects[:8]])
    attributes.model = model
    chunks: list[Chunk] = []
    description = str(enrichment.get("description") or "")
    if description or attributes.ocr:
        chunks.append(
            Chunk(
                chunk_id=stable_id(f"{attributes.source_path}:visual_pdf:{description[:160]}:{attributes.ocr[:160]}", prefix="chk_"),
                source_path=attributes.source_path,
                normalized_path=attributes.normalized_path,
                span="visual",
                text="\n".join(part for part in [attributes.summary, description, attributes.ocr] if part),
                summary=attributes.summary,
                tags=attributes.tags[:20],
                evidence_type=EvidenceType.DOC.value,
            )
        )
    for item in attributes.segments:
        if not isinstance(item, dict):
            continue
        span = str(item.get("time") or "visual")
        segment_text = str(item.get("description") or "").strip()
        if not segment_text:
            continue
        chunks.append(
            Chunk(
                chunk_id=stable_id(f"{attributes.source_path}:{span}:{segment_text[:180]}", prefix="chk_"),
                source_path=attributes.source_path,
                normalized_path=attributes.normalized_path,
                span=span,
                text=segment_text,
                summary=_summary(segment_text, limit=160),
                tags=attributes.tags[:20],
                evidence_type=EvidenceType.DOC.value,
            )
        )
    attributes.chunks = chunks or _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        attributes.summary,
        evidence_type=EvidenceType.DOC.value,
        tags=attributes.tags,
    )


def _apply_media_enrichment(attributes: Attributes, enrichment: dict, *, model: str) -> None:
    attributes.status = FileStatus.ACTIVE.value
    attributes.summary = str(enrichment.get("summary") or "Media visual normalization.").strip()[:240]
    attributes.ocr = str(enrichment.get("ocr") or "").strip()
    attributes.objects = _string_list(enrichment.get("objects"))
    attributes.visible_text = _string_list(enrichment.get("visible_text"))
    attributes.segments = enrichment.get("segments", []) if isinstance(enrichment.get("segments"), list) else []
    attributes.inferences = _string_list(enrichment.get("inferences"))
    attributes.tags = _dedupe(["llm_normalized", *attributes.tags, *_string_list(enrichment.get("tags")), *attributes.objects[:8]])
    attributes.model = model
    text_parts = [attributes.summary, str(enrichment.get("description") or ""), attributes.ocr]
    for segment in attributes.segments:
        if isinstance(segment, dict):
            text_parts.append(f"{segment.get('time', '')}: {segment.get('description', '')}")
    attributes.chunks = _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        "\n".join(part for part in text_parts if part),
        evidence_type=EvidenceType.MEDIA.value,
        tags=attributes.tags,
    )


def _ensure_media_chunks(attributes: Attributes, *, metadata: dict | None = None) -> None:
    if attributes.chunks:
        return
    metadata = metadata or {}
    text = "\n".join(
        [
            attributes.summary,
            f"Source: {attributes.source_path}",
            f"File type: {attributes.file_type}",
            "Tags: " + ", ".join(attributes.tags),
            "Metadata: " + json.dumps(metadata, ensure_ascii=False),
        ]
    )
    attributes.chunks = _chunk_text(
        attributes.source_path,
        attributes.normalized_path,
        text,
        evidence_type=EvidenceType.MEDIA.value,
        tags=attributes.tags,
    )


def _media_markdown(title: str, attributes: Attributes, *, metadata: dict | None = None) -> str:
    segment_lines = []
    for item in attributes.segments:
        if isinstance(item, dict):
            segment_lines.append(f"- `{item.get('time', '')}`: {item.get('description', '')}".strip())
    metadata = metadata or {}
    return "\n".join(
        [
            f"# {title}",
            "",
            f"Source: `{attributes.source_path}`",
            "",
            "## Summary",
            "",
            attributes.summary,
            "",
            "## Description",
            "",
            attributes.chunks[0].text if attributes.chunks else "No detailed visual description is available yet.",
            "",
            "## OCR / Visible Text",
            "",
            attributes.ocr or "No OCR text reported.",
            "",
            "## Segments",
            "",
            "\n".join(segment_lines) if segment_lines else "No segment-level details reported.",
            "",
            "## Tags",
            "",
            ", ".join(f"`{tag}`" for tag in attributes.tags),
            "",
            "## Metadata",
            "",
            "\n".join(f"- {key}: `{value}`" for key, value in metadata.items()) or "- none",
            "",
            f"Attributes: `{_attributes_path(attributes.source_path)}`",
        ]
    )


def _base_attributes(relative_path: str, normalized_path: str, source_file: Path) -> Attributes:
    suffix = _archive_suffix(source_file.name) if _archive_suffix(source_file.name) in ARCHIVE_EXTENSIONS else source_file.suffix.lower()
    file_type = suffix.lstrip(".") or "file"
    return Attributes(
        source_path=relative_path,
        normalized_path=normalized_path,
        file_type=file_type,
        tags=[file_type],
    )


def _chunk_text(
    source_path: str,
    normalized_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    max_chars: int = 2400,
    start_line_offset: int = 0,
) -> list[Chunk]:
    lines = text.splitlines()
    chunks: list[Chunk] = []
    buffer: list[str] = []
    start_line = 1
    for index, line in enumerate(lines, start=1):
        if len(line) >= max_chars:
            if buffer:
                chunk_text = "\n".join(buffer).strip()
                if chunk_text:
                    chunks.append(
                        _chunk(
                            source_path,
                            normalized_path,
                            start_line + start_line_offset,
                            index - 1 + start_line_offset,
                            chunk_text,
                            evidence_type,
                            tags,
                        )
                    )
                buffer = []
            for offset in range(0, len(line), max_chars):
                part = line[offset : offset + max_chars].strip()
                if part:
                    chunks.append(
                        _chunk(
                            source_path,
                            normalized_path,
                            index + start_line_offset,
                            index + start_line_offset,
                            part,
                            evidence_type,
                            tags,
                        )
                    )
            continue
        if not buffer:
            start_line = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(
                    _chunk(
                        source_path,
                        normalized_path,
                        start_line + start_line_offset,
                        index + start_line_offset,
                        chunk_text,
                        evidence_type,
                        tags,
                    )
                )
            buffer = []
    if buffer:
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(
                _chunk(
                    source_path,
                    normalized_path,
                    start_line + start_line_offset,
                    len(lines) + start_line_offset,
                    chunk_text,
                    evidence_type,
                    tags,
                )
            )
    if not chunks and text.strip():
        chunks.append(_chunk(source_path, normalized_path, 1 + start_line_offset, 1 + start_line_offset, text.strip(), evidence_type, tags))
    return chunks


def _chunk_markdown_sections(
    source_path: str,
    normalized_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    max_chars: int = 3600,
) -> list[Chunk]:
    lines = text.splitlines()
    heading_lines = [
        (index, _clean_markdown_inline(match.group(2)))
        for index, line in enumerate(lines, start=1)
        if (match := re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line))
    ]
    if not heading_lines:
        return _chunk_text(source_path, normalized_path, text, evidence_type=evidence_type, tags=tags)
    sections: list[tuple[int, int, str]] = []
    if heading_lines[0][0] > 1:
        sections.append((1, heading_lines[0][0] - 1, "Document Preamble"))
    for position, (start, title) in enumerate(heading_lines):
        end = heading_lines[position + 1][0] - 1 if position + 1 < len(heading_lines) else len(lines)
        sections.append((start, end, title))
    chunks: list[Chunk] = []
    for start, end, title in sections:
        section_text = "\n".join(lines[start - 1 : end]).strip()
        if not section_text:
            continue
        section_tags = _dedupe([*tags, "markdown_section", _tag_token(title)])[:20]
        if len(section_text) > max_chars:
            chunks.extend(
                _chunk_text(
                    source_path,
                    normalized_path,
                    section_text,
                    evidence_type=evidence_type,
                    tags=section_tags,
                    max_chars=2400,
                    start_line_offset=start - 1,
                )
            )
            continue
        chunks.append(
            Chunk(
                chunk_id=stable_id(f"{source_path}:{start}:{end}:{title}:{section_text}", prefix="chk_"),
                source_path=source_path,
                normalized_path=normalized_path,
                span=f"L{start}-L{end}",
                text=section_text,
                summary=_summary(f"{title}: {section_text}", limit=180),
                tags=section_tags,
                evidence_type=evidence_type,
            )
        )
    return chunks or _chunk_text(source_path, normalized_path, text, evidence_type=evidence_type, tags=tags)


def _chunk(
    source_path: str,
    normalized_path: str,
    start_line: int,
    end_line: int,
    text: str,
    evidence_type: str,
    tags: list[str],
) -> Chunk:
    chunk_id = stable_id(f"{source_path}:{start_line}:{end_line}:{text}", prefix="chk_")
    return Chunk(
        chunk_id=chunk_id,
        source_path=source_path,
        normalized_path=normalized_path,
        span=f"L{start_line}-L{end_line}",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=evidence_type,
    )


def _extract_markdown_metadata(text: str) -> dict[str, Any]:
    headings = _markdown_headings(text)
    tasks = _markdown_tasks(text)
    links = _markdown_links(text)
    front_matter_keys = _markdown_front_matter_keys(text)
    symbol_details: list[dict[str, Any]] = []
    symbol_details.extend(
        {"name": item["name"], "kind": f"h{item['level']}", "line": item["line"]}
        for item in headings
    )
    symbol_details.extend(
        {"name": item["text"][:100], "kind": "task_done" if item["checked"] else "task_open", "line": item["line"]}
        for item in tasks
    )
    symbol_details.extend(
        {"name": item["label"] or item["url"], "kind": "link", "line": item["line"]}
        for item in links
    )
    symbol_details.extend(
        {"name": key, "kind": "config_key", "line": _markdown_front_matter_key_line(text, key)}
        for key in front_matter_keys
    )
    return {
        "headings": headings,
        "tasks": tasks,
        "links": links,
        "front_matter_keys": front_matter_keys,
        "symbol_details": _dedupe_symbol_details(symbol_details),
    }


def _markdown_headings(text: str) -> list[dict[str, Any]]:
    headings: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if not match:
            continue
        headings.append(
            {
                "name": _clean_markdown_inline(match.group(2)),
                "level": len(match.group(1)),
                "line": line_number,
            }
        )
    return headings[:120]


def _markdown_tasks(text: str) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"^\s*[-*+]\s+\[([ xX])\]\s+(.+?)\s*$", line)
        if not match:
            continue
        tasks.append(
            {
                "checked": match.group(1).casefold() == "x",
                "text": _clean_markdown_inline(match.group(2)),
                "line": line_number,
            }
        )
    return tasks[:200]


def _markdown_links(text: str) -> list[dict[str, Any]]:
    links: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        for match in re.finditer(r"\[([^\]]{1,160})\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", line):
            if match.start() > 0 and line[match.start() - 1] == "!":
                continue
            links.append(
                {
                    "label": _clean_markdown_inline(match.group(1)),
                    "url": match.group(2).strip(),
                    "line": line_number,
                }
            )
    return links[:200]


def _markdown_front_matter_keys(text: str) -> list[str]:
    block = _markdown_front_matter_block(text)
    if block is None:
        return []
    marker, content, _start_line, _end_line = block
    data: Any = None
    try:
        if marker == "---":
            import yaml

            data = yaml.safe_load(content)
        elif marker == "+++":
            data = tomllib.loads(content)
    except Exception:
        data = None
    if isinstance(data, dict):
        return _flatten_config_paths(data)[:100]
    keys = re.findall(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]", content, flags=re.MULTILINE)
    return _dedupe(keys)[:100]


def _markdown_front_matter_block(text: str) -> tuple[str, str, int, int] | None:
    lines = text.splitlines()
    if not lines or lines[0].strip() not in {"---", "+++"}:
        return None
    marker = lines[0].strip()
    for index, line in enumerate(lines[1:80], start=2):
        if line.strip() == marker:
            return marker, "\n".join(lines[1 : index - 1]), 1, index
    return None


def _markdown_front_matter_key_line(text: str, key: str) -> int:
    block = _markdown_front_matter_block(text)
    if block is None:
        return 0
    _marker, content, start_line, _end_line = block
    leaf = re.sub(r"\[\d+\]", "", key).split(".")[-1]
    if not leaf:
        return 0
    for offset, line in enumerate(content.splitlines(), start=1):
        if re.search(rf"^\s*{re.escape(leaf)}\s*[:=]", line):
            return start_line + offset
    return start_line


def _clean_markdown_inline(text: str) -> str:
    cleaned = re.sub(r"`([^`]+)`", r"\1", text)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"[*_~]+", "", cleaned)
    return " ".join(cleaned.strip().split())


def _tag_token(text: str) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff.-]+", "_", text.casefold()).strip("_")
    return cleaned[:80] if cleaned else "section"


def _dedupe_symbol_details(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for item in items:
        name = str(item.get("name") or "").strip()
        kind = str(item.get("kind") or "symbol").strip() or "symbol"
        line = int(item.get("line") or 0)
        if not name:
            continue
        key = (name.casefold(), kind.casefold(), line)
        if key in seen:
            continue
        seen.add(key)
        result.append({"name": name, "kind": kind, "line": line})
    return result[:220]


def _extract_symbols(text: str, suffix: str) -> list[str]:
    patterns = [
        r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\b(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\b(?:export\s+)?(?:class|struct|enum|interface|trait|type)\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|[A-Za-z_][A-Za-z0-9_]*\s*=>)",
    ]
    symbols: list[str] = []
    for pattern in patterns:
        symbols.extend(re.findall(pattern, text))
    if suffix in {".h", ".hpp", ".c", ".cc", ".cpp"}:
        symbols.extend(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?[{;]", text))
    if suffix == ".rs":
        symbols.extend(re.findall(r"\b(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)", text))
        symbols.extend(re.findall(r"\b(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)", text))
        symbols.extend(re.findall(r"\bimpl(?:\s+[A-Za-z_][A-Za-z0-9_:<>]*)?\s+for\s+([A-Za-z_][A-Za-z0-9_:<>]*)", text))
    if suffix == ".lua":
        symbols.extend(re.findall(r"\b(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.:]*)", text))
        symbols.extend(re.findall(r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s*=\s*function\b", text))
    if suffix in {".sh"}:
        symbols.extend(re.findall(r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{", text, flags=re.MULTILINE))
    return _dedupe(symbols)[:80]


def _extract_imports(text: str, suffix: str) -> list[str]:
    imports: list[str] = []
    if suffix == ".py":
        imports.extend(re.findall(r"^\s*from\s+([A-Za-z0-9_./-]+)\s+import\b", text, flags=re.MULTILINE))
        imports.extend(re.findall(r"^\s*import\s+([A-Za-z0-9_./-]+)(?:\s|$)", text, flags=re.MULTILINE))
    if suffix in {".js", ".jsx", ".ts", ".tsx"}:
        imports.extend(re.findall(r'^\s*import\s+(?:type\s+)?[^;\n]*?\s+from\s+["\']([^"\']+)["\']', text, flags=re.MULTILINE))
        imports.extend(re.findall(r'^\s*import\s+["\']([^"\']+)["\']', text, flags=re.MULTILINE))
    imports.extend(re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', text, flags=re.MULTILINE))
    imports.extend(re.findall(r'^\s*(?:const|let|var)?\s*\w*\s*=\s*require\(["\']([^"\']+)["\']\)', text, flags=re.MULTILINE))
    if suffix == ".rs":
        imports.extend(re.findall(r"^\s*use\s+([A-Za-z0-9_:{}*,\s]+);", text, flags=re.MULTILINE))
        imports.extend(re.findall(r"^\s*mod\s+([A-Za-z_][A-Za-z0-9_]*);", text, flags=re.MULTILINE))
    if suffix == ".lua":
        imports.extend(re.findall(r'^\s*(?:local\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=\s*require\s*\(?["\']([^"\']+)["\']\)?', text, flags=re.MULTILINE))
    return _dedupe(imports)[:80]


def _extract_config_keys(text: str, suffix: str) -> list[str]:
    keys: list[str] = []
    if suffix in MARKDOWN_EXTENSIONS:
        keys.extend(_markdown_front_matter_keys(text))
    if suffix in CONFIG_EXTENSIONS:
        keys.extend(re.findall(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]", text, flags=re.MULTILINE))
        keys.extend(re.findall(r'"([A-Za-z0-9_.-]+)"\s*:', text))
        keys.extend(_structured_config_paths(text, suffix))
    return _dedupe(keys)[:100]


def _extract_symbol_details(text: str, suffix: str) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        patterns: list[tuple[str, str]] = [
            ("function", r"\bdef\s+([A-Za-z_][A-Za-z0-9_]*)"),
            ("class", r"\bclass\s+([A-Za-z_][A-Za-z0-9_]*)"),
            ("function", r"\b(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_][A-Za-z0-9_]*)"),
            ("class", r"\b(?:struct|enum|interface|trait|type)\s+([A-Za-z_][A-Za-z0-9_]*)"),
            ("function", r"\b(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>|[A-Za-z_][A-Za-z0-9_]*\s*=>)"),
        ]
        if suffix in {".h", ".hpp", ".c", ".cc", ".cpp"}:
            patterns.append(("function", r"^\s*(?:[A-Za-z_][A-Za-z0-9_:<>*&\s]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?[{;]"))
        if suffix == ".rs":
            patterns.extend(
                [
                    ("function", r"\b(?:pub(?:\([^)]*\))?\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)"),
                    ("module", r"\b(?:pub\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)"),
                ]
            )
        if suffix == ".lua":
            patterns.extend(
                [
                    ("function", r"\b(?:local\s+)?function\s+([A-Za-z_][A-Za-z0-9_.:]*)"),
                    ("function", r"\b([A-Za-z_][A-Za-z0-9_.:]*)\s*=\s*function\b"),
                ]
            )
        if suffix == ".sh":
            patterns.append(("function", r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*\(\)\s*\{"))
        for kind, pattern in patterns:
            match = re.search(pattern, line)
            if match:
                details.append({"name": match.group(1), "kind": kind, "line": line_number})
        if suffix in CONFIG_EXTENSIONS:
            config_match = re.search(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]", line)
            if config_match:
                details.append({"name": config_match.group(1), "kind": "config_key", "line": line_number})
        import_patterns = [r'^\s*#include\s+[<"]([^>"]+)[>"]']
        if suffix == ".py":
            import_patterns.extend(
                [
                    r"^\s*from\s+([A-Za-z0-9_./-]+)\s+import\b",
                    r"^\s*import\s+([A-Za-z0-9_./-]+)(?:\s|$)",
                ]
            )
        if suffix in {".js", ".jsx", ".ts", ".tsx"}:
            import_patterns.extend(
                [
                    r'^\s*import\s+(?:type\s+)?[^;\n]*?\s+from\s+["\']([^"\']+)["\']',
                    r'^\s*import\s+["\']([^"\']+)["\']',
                    r'^\s*(?:const|let|var)?\s*\w*\s*=\s*require\(["\']([^"\']+)["\']\)',
                ]
            )
        if suffix == ".rs":
            import_patterns.extend([r"^\s*use\s+([A-Za-z0-9_:{}*,\s]+);", r"^\s*mod\s+([A-Za-z_][A-Za-z0-9_]*);"])
        if suffix == ".lua":
            import_patterns.append(r'^\s*(?:local\s+)?[A-Za-z_][A-Za-z0-9_]*\s*=\s*require\s*\(?["\']([^"\']+)["\']\)?')
        for pattern in import_patterns:
            import_match = re.search(pattern, line)
            if import_match:
                details.append({"name": import_match.group(1), "kind": "import", "line": line_number})
    for path in _structured_config_paths(text, suffix):
        details.append({"name": path, "kind": "config_key", "line": _config_path_line(text, path)})
    seen: set[tuple[str, str, int]] = set()
    result: list[dict[str, Any]] = []
    for item in details:
        key = (str(item["name"]), str(item["kind"]), int(item["line"]))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result[:160]


def _structured_config_paths(text: str, suffix: str) -> list[str]:
    data = _parse_structured_config(text, suffix)
    if data is None:
        return []
    return _flatten_config_paths(data)


def _parse_structured_config(text: str, suffix: str) -> Any:
    suffix = suffix.casefold()
    try:
        if suffix == ".json":
            return json.loads(text)
        if suffix in {".yaml", ".yml"}:
            import yaml

            return yaml.safe_load(text)
        if suffix == ".toml":
            return tomllib.loads(text)
        if suffix == ".ini":
            parser = configparser.ConfigParser()
            parser.read_string(text)
            return {section: dict(parser.items(section)) for section in parser.sections()}
    except Exception:
        return None
    return None


def _flatten_config_paths(value: Any, prefix: str = "") -> list[str]:
    paths: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            path = f"{prefix}.{key_text}" if prefix else key_text
            paths.append(path)
            paths.extend(_flatten_config_paths(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value[:20]):
            path = f"{prefix}[{index}]" if prefix else f"[{index}]"
            if isinstance(child, (dict, list)):
                paths.append(path)
                paths.extend(_flatten_config_paths(child, path))
    return _dedupe(paths)[:120]


def _config_path_line(text: str, path: str) -> int:
    leaf = re.sub(r"\[\d+\]", "", path).split(".")[-1]
    if not leaf:
        return 0
    patterns = [
        rf'^\s*"{re.escape(leaf)}"\s*:',
        rf"^\s*{re.escape(leaf)}\s*[:=]",
    ]
    for line_number, line in enumerate(text.splitlines(), start=1):
        if any(re.search(pattern, line) for pattern in patterns):
            return line_number
    return 0


def _read_xlsx_preview(path: Path) -> list[tuple[str, list[list[str]]]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    with zipfile.ZipFile(path) as archive:
        shared = _xlsx_shared_strings(archive, ns)
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall(f"{rel_ns}Relationship")}
        result = []
        for sheet in workbook.findall(f"{ns}sheets/{ns}sheet")[:20]:
            rel_id = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = rel_targets.get(rel_id, "")
            sheet_path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
            indexed_rows: dict[int, list[str]] = {}
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
            fallback_row_index = 0
            for row in sheet_root.findall(f"{ns}sheetData/{ns}row")[:80]:
                row_number = row.attrib.get("r", "")
                if row_number.isdigit():
                    row_index = max(int(row_number) - 1, 0)
                else:
                    row_index = fallback_row_index
                indexed_values: dict[int, str] = {}
                fallback_index = 0
                for cell in row.findall(f"{ns}c"):
                    column_index = _xlsx_cell_column_index(cell.attrib.get("r", ""))
                    if column_index is None:
                        while fallback_index in indexed_values:
                            fallback_index += 1
                        column_index = fallback_index
                    indexed_values[column_index] = _xlsx_cell_value(cell, ns, shared)
                    fallback_index = max(fallback_index, column_index + 1)
                values = [
                    indexed_values.get(index, "")
                    for index in range(max(indexed_values) + 1)
                ] if indexed_values else []
                if any(item.strip() for item in values):
                    indexed_rows[row_index] = values
                fallback_row_index = max(fallback_row_index, row_index + 1)
            rows = _apply_xlsx_merges(indexed_rows, _xlsx_merge_ranges(sheet_root, ns))
            result.append((sheet.attrib.get("name", "Sheet"), rows))
        return result


def _read_xlsx_cell_values(archive: zipfile.ZipFile, *, max_rows: int = 5000) -> dict[str, dict[tuple[int, int], str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    shared = _xlsx_shared_strings(archive, ns)
    values_by_sheet: dict[str, dict[tuple[int, int], str]] = {}
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        values: dict[tuple[int, int], str] = {}
        fallback_row_index = 0
        for row in sheet_root.findall(f"{ns}sheetData/{ns}row")[:max_rows]:
            row_number = row.attrib.get("r", "")
            row_index = max(int(row_number) - 1, 0) if row_number.isdigit() else fallback_row_index
            fallback_column_index = 0
            for cell in row.findall(f"{ns}c"):
                column_index = _xlsx_cell_column_index(cell.attrib.get("r", ""))
                if column_index is None:
                    while (row_index, fallback_column_index) in values:
                        fallback_column_index += 1
                    column_index = fallback_column_index
                value = _xlsx_cell_value(cell, ns, shared).strip()
                if value:
                    values[(row_index, column_index)] = value
                fallback_column_index = max(fallback_column_index, column_index + 1)
            fallback_row_index = max(fallback_row_index, row_index + 1)
        values_by_sheet[sheet_name.casefold()] = values
    return values_by_sheet


def _xlsx_shared_strings(archive: zipfile.ZipFile, ns: str) -> list[str]:
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    except Exception:
        return []
    return ["".join(node.text or "" for node in item.iter(f"{ns}t")) for item in root.findall(f"{ns}si")]


def _read_xlsx_comments(path: Path) -> list[str]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    comments: list[str] = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not re.fullmatch(r"xl/comments\d*\.xml", name):
                continue
            try:
                root = ElementTree.fromstring(archive.read(name))
            except Exception:
                continue
            authors = [
                "".join(author.itertext()).strip()
                for author in root.findall(f"{ns}authors/{ns}author")
            ]
            for item in root.findall(f"{ns}commentList/{ns}comment"):
                ref = item.attrib.get("ref", "")
                author_id = item.attrib.get("authorId", "")
                author = authors[int(author_id)] if author_id.isdigit() and int(author_id) < len(authors) else ""
                text = " ".join(" ".join("".join(node.itertext()).split()) for node in item.findall(f"{ns}text/{ns}r"))
                if not text:
                    text = " ".join("".join(item.itertext()).split())
                if text:
                    label = f"{ref} " if ref else ""
                    byline = f"({author}) " if author else ""
                    comments.append(f"{label}{byline}{text}".strip())
    return comments[:500]


def _read_xlsx_hyperlinks(path: Path) -> list[dict[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    links: list[dict[str, str]] = []
    with zipfile.ZipFile(path) as archive:
        for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
            try:
                root = ElementTree.fromstring(archive.read(sheet_path))
            except Exception:
                continue
            relationships = _ooxml_relationships(archive, sheet_path)
            for item in root.findall(f"{ns}hyperlinks/{ns}hyperlink"):
                ref = item.attrib.get("ref", "")
                rel_id = item.attrib.get(rel_attr, "")
                location = item.attrib.get("location", "")
                display = item.attrib.get("display", "") or item.attrib.get("tooltip", "") or ref
                target = relationships.get(rel_id, {}).get("target", "")
                if not target and location:
                    target = f"#{location}"
                if not target:
                    continue
                links.append(
                    {
                        "sheet": sheet_name,
                        "ref": ref,
                        "label": display or target,
                        "target": target,
                    }
                )
    return links[:500]


def _extract_xlsx_workbook_structure(archive: zipfile.ZipFile) -> dict[str, list[dict[str, Any]]]:
    structure = {
        "sheets": _extract_xlsx_sheet_metadata(archive),
        "defined_names": _extract_xlsx_defined_names(archive),
        "tables": _extract_xlsx_tables(archive),
        "data_validations": _extract_xlsx_data_validations(archive),
        "pivot_tables": _extract_xlsx_pivot_tables(archive),
        "charts": _extract_xlsx_charts(archive),
    }
    return {key: value for key, value in structure.items() if value}


def _extract_xlsx_sheet_metadata(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    except Exception:
        return []
    sheets: list[dict[str, str]] = []
    for item in workbook.findall(f"{ns}sheets/{ns}sheet")[:200]:
        name = str(item.attrib.get("name") or "Sheet").strip()
        sheet_id = str(item.attrib.get("sheetId") or "").strip()
        state = str(item.attrib.get("state") or "visible").strip()
        if name:
            sheets.append({"name": name, "sheet_id": sheet_id, "state": state or "visible"})
    return sheets


def _extract_xlsx_defined_names(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    except Exception:
        return []
    names: list[dict[str, str]] = []
    for item in workbook.findall(f"{ns}definedNames/{ns}definedName")[:500]:
        name = str(item.attrib.get("name") or "").strip()
        target = _clean_extracted_text(" ".join(item.itertext()))
        scope = str(item.attrib.get("localSheetId") or "").strip()
        hidden = str(item.attrib.get("hidden") or "").strip()
        if not name and not target:
            continue
        names.append({"name": name, "target": target, "scope": scope, "hidden": hidden})
    return names


def _extract_xlsx_tables(archive: zipfile.ZipFile) -> list[dict[str, Any]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    tables: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        relationships = _ooxml_relationships(archive, sheet_path)
        for table_part in sheet_root.findall(f"{ns}tableParts/{ns}tablePart")[:200]:
            rel_id = table_part.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = relationships.get(rel_id, {}).get("target", "")
            if not target:
                continue
            table_path = _resolve_ooxml_target(sheet_path, target)
            if table_path in seen or table_path not in archive.namelist():
                continue
            seen.add(table_path)
            parsed = _read_xlsx_table_definition(archive, table_path)
            if parsed:
                parsed["sheet"] = sheet_name
                parsed["path"] = table_path
                tables.append(parsed)
    return tables[:500]


def _read_xlsx_table_definition(archive: zipfile.ZipFile, table_path: str) -> dict[str, Any] | None:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        root = ElementTree.fromstring(archive.read(table_path))
    except Exception:
        return None
    name = str(root.attrib.get("displayName") or root.attrib.get("name") or "").strip()
    ref = str(root.attrib.get("ref") or "").strip()
    table_id = str(root.attrib.get("id") or "").strip()
    columns = [
        str(column.attrib.get("name") or "").strip()
        for column in root.findall(f"{ns}tableColumns/{ns}tableColumn")[:200]
        if str(column.attrib.get("name") or "").strip()
    ]
    if not any([name, ref, columns]):
        return None
    return {"name": name, "ref": ref, "id": table_id, "columns": columns}


def _extract_xlsx_data_validations(archive: zipfile.ZipFile) -> list[dict[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    validations: list[dict[str, str]] = []
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        for item in sheet_root.findall(f"{ns}dataValidations/{ns}dataValidation")[:500]:
            validation_type = str(item.attrib.get("type") or "").strip()
            operator = str(item.attrib.get("operator") or "").strip()
            sqref = str(item.attrib.get("sqref") or "").strip()
            allow_blank = str(item.attrib.get("allowBlank") or "").strip()
            prompt_title = str(item.attrib.get("promptTitle") or "").strip()
            prompt = str(item.attrib.get("prompt") or "").strip()
            error_title = str(item.attrib.get("errorTitle") or "").strip()
            error = str(item.attrib.get("error") or "").strip()
            formula1 = _clean_extracted_text(" ".join(item.findtext(f"{ns}formula1", default="").split()))
            formula2 = _clean_extracted_text(" ".join(item.findtext(f"{ns}formula2", default="").split()))
            if not any([validation_type, operator, sqref, formula1, formula2, prompt, error]):
                continue
            validations.append(
                {
                    "sheet": sheet_name,
                    "ref": sqref,
                    "type": validation_type,
                    "operator": operator,
                    "formula1": formula1[:1_000],
                    "formula2": formula2[:1_000],
                    "allow_blank": allow_blank,
                    "prompt_title": prompt_title[:300],
                    "prompt": prompt[:1_000],
                    "error_title": error_title[:300],
                    "error": error[:1_000],
                }
            )
    return validations[:500]


def _extract_xlsx_pivot_tables(archive: zipfile.ZipFile) -> list[dict[str, Any]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_attr = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    pivots: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        relationships = _ooxml_relationships(archive, sheet_path)
        for item in sheet_root.findall(f"{ns}pivotTableDefinitions/{ns}pivotTableDefinition")[:200]:
            rel_id = item.attrib.get(rel_attr, "")
            target = relationships.get(rel_id, {}).get("target", "")
            if not target:
                continue
            pivot_path = _resolve_ooxml_target(sheet_path, target)
            if pivot_path in seen or pivot_path not in archive.namelist():
                continue
            seen.add(pivot_path)
            parsed = _read_xlsx_pivot_table_definition(archive, pivot_path)
            if parsed:
                parsed["sheet"] = sheet_name
                parsed["path"] = pivot_path
                pivots.append(parsed)
    return pivots[:500]


def _read_xlsx_pivot_table_definition(archive: zipfile.ZipFile, pivot_path: str) -> dict[str, Any] | None:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        root = ElementTree.fromstring(archive.read(pivot_path))
    except Exception:
        return None
    name = str(root.attrib.get("name") or "").strip()
    cache_id = str(root.attrib.get("cacheId") or "").strip()
    data_caption = str(root.attrib.get("dataCaption") or "").strip()
    grand_total_caption = str(root.attrib.get("grandTotalCaption") or "").strip()
    location = root.find(f"{ns}location")
    ref = str(location.attrib.get("ref") or "").strip() if location is not None else ""
    fields = _xlsx_pivot_field_names(root, ns)
    row_fields = _xlsx_pivot_axis_field_names(root, ns, "rowFields", fields)
    col_fields = _xlsx_pivot_axis_field_names(root, ns, "colFields", fields)
    page_fields = _xlsx_pivot_axis_field_names(root, ns, "pageFields", fields)
    data_fields = []
    for item in root.findall(f"{ns}dataFields/{ns}dataField")[:200]:
        field_name = _clean_extracted_text(str(item.attrib.get("name") or ""))
        subtotal = _clean_extracted_text(str(item.attrib.get("subtotal") or ""))
        fld_index = _safe_int(item.attrib.get("fld"))
        source_name = fields[fld_index] if fld_index is not None and 0 <= fld_index < len(fields) else ""
        if any([field_name, source_name, subtotal]):
            data_fields.append({"name": field_name, "source": source_name, "subtotal": subtotal})
    source = _extract_xlsx_pivot_cache_source(archive, pivot_path, cache_id)
    if not any([name, ref, fields, row_fields, col_fields, page_fields, data_fields, source]):
        return None
    return {
        "name": name,
        "ref": ref,
        "cache_id": cache_id,
        "data_caption": data_caption,
        "grand_total_caption": grand_total_caption,
        "source": source,
        "fields": fields,
        "row_fields": row_fields,
        "column_fields": col_fields,
        "page_fields": page_fields,
        "data_fields": data_fields,
    }


def _xlsx_pivot_field_names(root: ElementTree.Element, ns: str) -> list[str]:
    names: list[str] = []
    for index, item in enumerate(root.findall(f"{ns}pivotFields/{ns}pivotField")[:500]):
        name = _clean_extracted_text(str(item.attrib.get("name") or ""))
        names.append(name or f"field_{index}")
    return names


def _xlsx_pivot_axis_field_names(root: ElementTree.Element, ns: str, axis_name: str, fields: list[str]) -> list[str]:
    names: list[str] = []
    for item in root.findall(f"{ns}{axis_name}/{ns}field")[:200]:
        index = _safe_int(item.attrib.get("x"))
        if index is not None and 0 <= index < len(fields):
            names.append(fields[index])
    return _dedupe(names)


def _safe_int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _extract_xlsx_pivot_cache_source(archive: zipfile.ZipFile, pivot_path: str, cache_id: str) -> str:
    relationships = _ooxml_relationships(archive, pivot_path)
    cache_targets = [
        _resolve_ooxml_target(pivot_path, rel.get("target", ""))
        for rel in relationships.values()
        if "pivotCacheDefinition" in rel.get("type", "") and rel.get("target")
    ]
    if not cache_targets:
        cache_targets = [
            name
            for name in archive.namelist()
            if name.startswith("xl/pivotCache/") and name.endswith(".xml") and (not cache_id or cache_id in name)
        ]
    for cache_path in cache_targets[:5]:
        if cache_path not in archive.namelist():
            continue
        try:
            root = ElementTree.fromstring(archive.read(cache_path))
        except Exception:
            continue
        for node in root.iter():
            if _xml_local_name(node.tag) != "worksheetSource":
                continue
            parts = [
                str(node.attrib.get("sheet") or "").strip(),
                str(node.attrib.get("name") or "").strip(),
                str(node.attrib.get("ref") or "").strip(),
            ]
            source = " ".join(part for part in parts if part)
            if source:
                return source
    return ""


def _extract_xlsx_charts(archive: zipfile.ZipFile) -> list[dict[str, Any]]:
    charts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sheet_name, drawing_path in _xlsx_drawing_paths(archive):
        relationships = _ooxml_relationships(archive, drawing_path)
        try:
            drawing_root = ElementTree.fromstring(archive.read(drawing_path))
        except Exception:
            continue
        for node in drawing_root.iter():
            if _xml_local_name(node.tag) != "chart":
                continue
            rel_id = node.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = relationships.get(rel_id, {}).get("target", "")
            if not target:
                continue
            chart_path = _resolve_ooxml_target(drawing_path, target)
            if chart_path in seen or chart_path not in archive.namelist():
                continue
            seen.add(chart_path)
            parsed = _read_xlsx_chart_definition(archive, chart_path)
            if parsed:
                parsed["sheet"] = sheet_name
                parsed["path"] = chart_path
                charts.append(parsed)
    if not charts:
        for chart_path in sorted(name for name in archive.namelist() if re.fullmatch(r"xl/charts/chart\d+\.xml", name)):
            parsed = _read_xlsx_chart_definition(archive, chart_path)
            if parsed:
                parsed["sheet"] = Path(chart_path).stem
                parsed["path"] = chart_path
                charts.append(parsed)
    return charts[:500]


def _read_xlsx_chart_definition(archive: zipfile.ZipFile, chart_path: str) -> dict[str, Any] | None:
    try:
        root = ElementTree.fromstring(archive.read(chart_path))
    except Exception:
        return None
    title = ""
    chart_type = ""
    for node in root.iter():
        local_name = _xml_local_name(node.tag)
        if local_name == "title" and not title:
            title = _chart_text(node)
        elif local_name.endswith("Chart") and local_name not in {"chart", "plotArea"} and not chart_type:
            chart_type = local_name
    series: list[str] = []
    categories: list[str] = []
    values: list[str] = []
    for ser in (node for node in root.iter() if _xml_local_name(node.tag) == "ser"):
        tx = next((child for child in ser.iter() if _xml_local_name(child.tag) == "tx"), None)
        name = _chart_text(tx) if tx is not None else ""
        if name:
            series.append(name[:500])
        cat = next((child for child in ser.iter() if _xml_local_name(child.tag) == "cat"), None)
        if cat is not None:
            categories.extend(_chart_cache_values(cat)[:100])
        val = next((child for child in ser.iter() if _xml_local_name(child.tag) == "val"), None)
        if val is not None:
            values.extend(_chart_cache_values(val)[:100])
    series = _dedupe(series)[:100]
    categories = _dedupe(categories)[:200]
    values = _dedupe(values)[:100]
    if not any([title, chart_type, series, categories, values]):
        return None
    return {
        "title": title[:500],
        "type": chart_type,
        "series": series,
        "categories": categories,
        "values": values,
    }


def _chart_text(node: ElementTree.Element | None) -> str:
    if node is None:
        return ""
    parts = [
        child.text
        for child in node.iter()
        if _xml_local_name(child.tag) in {"t", "v"} and child.text and child.text.strip()
    ]
    return _clean_extracted_text(" ".join(parts))


def _chart_cache_values(node: ElementTree.Element) -> list[str]:
    values = [
        _clean_extracted_text(child.text)
        for child in node.iter()
        if _xml_local_name(child.tag) == "v" and child.text and child.text.strip()
    ]
    return [value for value in values if value]


def _render_xlsx_workbook_structure(structure: dict[str, list[dict[str, Any]]]) -> str:
    lines: list[str] = []
    sheets = structure.get("sheets") or []
    if sheets:
        lines.append("Sheets:")
        for item in sheets[:200]:
            sheet_id = f" id={item.get('sheet_id')}" if item.get("sheet_id") else ""
            state = item.get("state") or "visible"
            lines.append(f"- {item.get('name')}: state={state}{sheet_id}")
    defined_names = structure.get("defined_names") or []
    if defined_names:
        if lines:
            lines.append("")
        lines.append("Defined names:")
        for item in defined_names[:200]:
            suffix = []
            if item.get("scope"):
                suffix.append(f"scope={item.get('scope')}")
            if item.get("hidden"):
                suffix.append(f"hidden={item.get('hidden')}")
            if item.get("value"):
                suffix.append(f"value={item.get('value')}")
            suffix_text = f" ({', '.join(suffix)})" if suffix else ""
            lines.append(f"- {item.get('name')}: {item.get('target')}{suffix_text}")
            values = item.get("values") or []
            if values:
                for row in values[:10]:
                    row_text = " | ".join(str(cell) for cell in _string_list(row)[:12])
                    if row_text:
                        lines.append(f"  - {row_text}")
    tables = structure.get("tables") or []
    if tables:
        if lines:
            lines.append("")
        lines.append("Tables:")
        for item in tables[:200]:
            columns = ", ".join(_string_list(item.get("columns"))[:20])
            column_text = f" columns: {columns}" if columns else ""
            lines.append(f"- {item.get('sheet')}: {item.get('name')} {item.get('ref')}{column_text}".strip())
    validations = structure.get("data_validations") or []
    if validations:
        if lines:
            lines.append("")
        lines.append("Data validations:")
        for item in validations[:200]:
            details = []
            if item.get("type"):
                details.append(f"type={item.get('type')}")
            if item.get("operator"):
                details.append(f"operator={item.get('operator')}")
            if item.get("formula1"):
                details.append(f"formula1={item.get('formula1')}")
            if item.get("formula2"):
                details.append(f"formula2={item.get('formula2')}")
            if item.get("allow_blank"):
                details.append(f"allowBlank={item.get('allow_blank')}")
            if item.get("prompt"):
                details.append(f"prompt={item.get('prompt')}")
            if item.get("error"):
                details.append(f"error={item.get('error')}")
            detail_text = f" {'; '.join(details)}" if details else ""
            ref = item.get("ref") or ""
            lines.append(f"- {item.get('sheet')} {ref}:{detail_text}".strip())
    pivot_tables = structure.get("pivot_tables") or []
    if pivot_tables:
        if lines:
            lines.append("")
        lines.append("Pivot tables:")
        for item in pivot_tables[:200]:
            details = []
            if item.get("ref"):
                details.append(f"ref={item.get('ref')}")
            if item.get("source"):
                details.append(f"source={item.get('source')}")
            if item.get("row_fields"):
                details.append(f"rows={', '.join(_string_list(item.get('row_fields'))[:20])}")
            if item.get("column_fields"):
                details.append(f"columns={', '.join(_string_list(item.get('column_fields'))[:20])}")
            if item.get("page_fields"):
                details.append(f"filters={', '.join(_string_list(item.get('page_fields'))[:20])}")
            data_fields = []
            for field in item.get("data_fields") or []:
                name = str(field.get("name") or field.get("source") or "").strip()
                subtotal = str(field.get("subtotal") or "").strip()
                data_fields.append(f"{name} ({subtotal})" if subtotal and name else name or subtotal)
            if data_fields:
                details.append(f"values={', '.join(data_fields[:20])}")
            elif item.get("fields"):
                details.append(f"fields={', '.join(_string_list(item.get('fields'))[:30])}")
            detail_text = f" {'; '.join(details)}" if details else ""
            lines.append(f"- {item.get('sheet')}: {item.get('name')}{detail_text}".strip())
    charts = structure.get("charts") or []
    if charts:
        if lines:
            lines.append("")
        lines.append("Charts:")
        for item in charts[:200]:
            details = []
            if item.get("type"):
                details.append(f"type={item.get('type')}")
            if item.get("series"):
                details.append(f"series={', '.join(_string_list(item.get('series'))[:20])}")
            if item.get("categories"):
                details.append(f"categories={', '.join(_string_list(item.get('categories'))[:30])}")
            if item.get("values"):
                details.append(f"values={', '.join(_string_list(item.get('values'))[:30])}")
            detail_text = f" {'; '.join(details)}" if details else ""
            title = item.get("title") or Path(str(item.get("path") or "chart")).stem
            lines.append(f"- {item.get('sheet')}: {title}{detail_text}".strip())
    return "\n".join(lines)


def _xlsx_has_sheet_state(structure: dict[str, list[dict[str, Any]]], state: str) -> bool:
    target = state.casefold()
    return any(str(item.get("state") or "visible").casefold() == target for item in structure.get("sheets") or [])


def _enrich_xlsx_defined_name_values(
    structure: dict[str, list[dict[str, Any]]],
    sheets: list[tuple[str, list[list[str]]]],
    cell_values_by_sheet: dict[str, dict[tuple[int, int], str]] | None = None,
) -> None:
    values_by_sheet = {name.casefold(): rows for name, rows in sheets}
    cell_values_by_sheet = cell_values_by_sheet or {}
    for item in structure.get("defined_names") or []:
        target = str(item.get("target") or "")
        cell_range = _parse_xlsx_range_reference(target)
        if cell_range is None:
            continue
        sheet_name, start_row, start_column, end_row, end_column = cell_range
        selected_rows: list[list[str]] = []
        cell_values = cell_values_by_sheet.get(sheet_name.casefold())
        if cell_values is not None:
            for row_index in range(start_row, min(end_row + 1, start_row + 20)):
                selected = [
                    str(cell_values.get((row_index, column_index), "")).strip()
                    for column_index in range(start_column, min(end_column + 1, start_column + 12))
                ]
                if any(selected):
                    selected_rows.append(selected)
        else:
            rows = values_by_sheet.get(sheet_name.casefold())
            if rows is None or start_row >= len(rows):
                continue
            for row in rows[start_row : min(end_row + 1, len(rows), start_row + 20)]:
                selected = [str(row[index]).strip() if index < len(row) else "" for index in range(start_column, min(end_column + 1, start_column + 12))]
                if any(selected):
                    selected_rows.append(selected)
        if not selected_rows:
            continue
        if start_row == end_row and start_column == end_column:
            value = selected_rows[0][0].strip()
            if value:
                item["value"] = value
        else:
            item["values"] = selected_rows


def _parse_xlsx_single_cell_reference(target: str) -> tuple[str, int, int] | None:
    cell_range = _parse_xlsx_range_reference(target)
    if cell_range is None:
        return None
    sheet, start_row, start_column, end_row, end_column = cell_range
    if start_row != end_row or start_column != end_column:
        return None
    return sheet, start_row, start_column


def _parse_xlsx_range_reference(target: str) -> tuple[str, int, int, int, int] | None:
    text = target.strip()
    cell_pattern = r"\$?(?P<col>[A-Za-z]{1,3})\$?(?P<row>\d+)"
    match = re.match(
        rf"^'(?P<quoted>(?:[^']|'')+)'!{cell_pattern}(?::{cell_pattern.replace('(?P<col>', '(?P<end_col>').replace('(?P<row>', '(?P<end_row>')})?$",
        text,
    )
    if match:
        sheet = match.group("quoted").replace("''", "'")
    else:
        match = re.match(
            rf"^(?P<sheet>[^!]+)!{cell_pattern}(?::{cell_pattern.replace('(?P<col>', '(?P<end_col>').replace('(?P<row>', '(?P<end_row>')})?$",
            text,
        )
        if not match:
            return None
        sheet = match.group("sheet")
    start_row = int(match.group("row")) - 1
    start_column = _xlsx_column_index(match.group("col"))
    end_row_text = match.groupdict().get("end_row")
    end_col_text = match.groupdict().get("end_col")
    end_row = int(end_row_text) - 1 if end_row_text else start_row
    end_column = _xlsx_column_index(end_col_text) if end_col_text else start_column
    if min(start_row, start_column, end_row, end_column) < 0:
        return None
    if end_row < start_row:
        start_row, end_row = end_row, start_row
    if end_column < start_column:
        start_column, end_column = end_column, start_column
    return sheet, start_row, start_column, end_row, end_column


def _xlsx_column_index(column: str) -> int:
    value = 0
    for char in column.upper():
        if not ("A" <= char <= "Z"):
            return -1
        value = value * 26 + (ord(char) - ord("A") + 1)
    return value - 1


def _xlsx_structure_symbol_details(structure: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    details: list[dict[str, Any]] = []
    for item in structure.get("sheets") or []:
        name = str(item.get("name") or "").strip()
        state = str(item.get("state") or "visible").strip()
        if name:
            kind = "hidden_sheet" if state in {"hidden", "veryHidden"} else "sheet"
            details.append({"name": name, "kind": kind, "line": 0})
    for item in structure.get("defined_names") or []:
        name = str(item.get("name") or "").strip()
        if name:
            details.append({"name": name, "kind": "defined_name", "line": 0})
        value = str(item.get("value") or "").strip()
        if value:
            details.append({"name": value, "kind": "defined_name_value", "line": 0})
        for row in item.get("values") or []:
            for cell in _string_list(row)[:50]:
                details.append({"name": cell, "kind": "defined_name_value", "line": 0})
    for item in structure.get("tables") or []:
        name = str(item.get("name") or "").strip()
        if name:
            details.append({"name": name, "kind": "table", "line": 0})
        for column in _string_list(item.get("columns"))[:50]:
            details.append({"name": column, "kind": "table_column", "line": 0})
    for item in structure.get("data_validations") or []:
        ref = str(item.get("ref") or "").strip()
        if ref:
            details.append({"name": ref, "kind": "data_validation", "line": 0})
        for key in ("formula1", "formula2", "prompt", "error"):
            value = str(item.get(key) or "").strip()
            if value:
                details.append({"name": value, "kind": "data_validation", "line": 0})
    for item in structure.get("pivot_tables") or []:
        name = str(item.get("name") or "").strip()
        if name:
            details.append({"name": name, "kind": "pivot_table", "line": 0})
        source = str(item.get("source") or "").strip()
        if source:
            details.append({"name": source, "kind": "pivot_source", "line": 0})
        for key, kind in (
            ("row_fields", "pivot_row_field"),
            ("column_fields", "pivot_column_field"),
            ("page_fields", "pivot_filter_field"),
            ("fields", "pivot_field"),
        ):
            for value in _string_list(item.get(key))[:50]:
                details.append({"name": value, "kind": kind, "line": 0})
        for field in item.get("data_fields") or []:
            name = str(field.get("name") or "").strip()
            if name:
                details.append({"name": name, "kind": "pivot_data_field", "line": 0})
            source_name = str(field.get("source") or "").strip()
            if source_name:
                details.append({"name": source_name, "kind": "pivot_field", "line": 0})
    for item in structure.get("charts") or []:
        title = str(item.get("title") or "").strip()
        if title:
            details.append({"name": title, "kind": "chart", "line": 0})
        chart_type = str(item.get("type") or "").strip()
        if chart_type:
            details.append({"name": chart_type, "kind": "chart_type", "line": 0})
        for value in _string_list(item.get("series"))[:50]:
            details.append({"name": value, "kind": "chart_series", "line": 0})
        for value in _string_list(item.get("categories"))[:100]:
            details.append({"name": value, "kind": "chart_category", "line": 0})
    return details


def _workbook_structure_chunk(source_path: str, normalized_path: str, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{source_path}:workbook_structure:{text[:240]}", prefix="chk_"),
        source_path=source_path,
        normalized_path=normalized_path,
        span="workbook_structure",
        text=text,
        summary=_summary(text, limit=160),
        tags=tags[:20],
        evidence_type=EvidenceType.DATA.value,
    )


def _xlsx_sheet_paths(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
    except Exception:
        return []
    rel_targets = {
        rel_id: rel.get("target", "")
        for rel_id, rel in _ooxml_relationships(archive, "xl/workbook.xml").items()
    }
    sheets: list[tuple[str, str]] = []
    for sheet in workbook.findall(f"{ns}sheets/{ns}sheet")[:20]:
        rel_id = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
        target = rel_targets.get(rel_id, "")
        if not target:
            continue
        sheet_path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
        sheets.append((sheet.attrib.get("name", "Sheet"), sheet_path))
    return sheets


def _xlsx_drawing_paths(archive: zipfile.ZipFile) -> list[tuple[str, str]]:
    drawings: list[tuple[str, str]] = []
    seen: set[str] = set()
    for sheet_name, sheet_path in _xlsx_sheet_paths(archive):
        try:
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
        except Exception:
            continue
        relationships = _ooxml_relationships(archive, sheet_path)
        for node in sheet_root.iter():
            if _xml_local_name(node.tag) != "drawing":
                continue
            rel_id = node.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = relationships.get(rel_id, {}).get("target", "")
            if not target:
                continue
            drawing_path = _resolve_ooxml_target(sheet_path, target)
            if drawing_path in seen or drawing_path not in archive.namelist():
                continue
            seen.add(drawing_path)
            drawings.append((sheet_name, drawing_path))
    if not drawings:
        for name in sorted(archive.namelist()):
            if re.fullmatch(r"xl/drawings/drawing\d+\.xml", name):
                drawings.append((Path(name).stem, name))
    return drawings[:500]


def _ooxml_relationships(archive: zipfile.ZipFile, part_name: str) -> dict[str, dict[str, str]]:
    parent = str(Path(part_name).parent).replace("\\", "/")
    filename = Path(part_name).name
    rels_path = f"{parent}/_rels/{filename}.rels" if parent != "." else f"_rels/{filename}.rels"
    if rels_path not in archive.namelist():
        return {}
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    try:
        root = ElementTree.fromstring(archive.read(rels_path))
    except Exception:
        return {}
    relationships: dict[str, dict[str, str]] = {}
    for rel in root.findall(f"{rel_ns}Relationship"):
        rel_id = rel.attrib.get("Id", "")
        target = rel.attrib.get("Target", "")
        if not rel_id or not target:
            continue
        relationships[rel_id] = {
            "target": target,
            "type": rel.attrib.get("Type", ""),
            "target_mode": rel.attrib.get("TargetMode", ""),
        }
    return relationships


def _xlsx_cell_value(cell: ElementTree.Element, ns: str, shared: list[str]) -> str:
    cell_type = cell.attrib.get("t", "")
    if cell_type == "inlineStr":
        return "".join(node.text or "" for node in cell.iter(f"{ns}t")).strip()
    formula = cell.find(f"{ns}f")
    formula_text = "" if formula is None or formula.text is None else formula.text.strip()
    value = cell.find(f"{ns}v")
    raw_value = "" if value is None or value.text is None else value.text
    rendered = ""
    if cell_type == "s":
        try:
            index = int(raw_value)
        except ValueError:
            rendered = ""
        else:
            rendered = shared[index] if 0 <= index < len(shared) else ""
    elif cell_type == "b":
        rendered = "TRUE" if raw_value == "1" else "FALSE"
    elif cell_type in {"str", "e"}:
        rendered = raw_value
    elif raw_value:
        rendered = raw_value
    else:
        rendered = "".join(node.text or "" for node in cell.iter(f"{ns}t")).strip()
    if formula_text:
        formula_value = f"={formula_text}"
        return f"{formula_value} -> {rendered}" if rendered else formula_value
    return rendered


def _xlsx_cell_column_index(ref: str) -> int | None:
    match = re.match(r"^([A-Za-z]+)\d+$", str(ref or ""))
    if not match:
        return None
    index = 0
    for char in match.group(1).upper():
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def _xlsx_cell_ref_indices(ref: str) -> tuple[int, int] | None:
    match = re.match(r"^([A-Za-z]+)(\d+)$", str(ref or ""))
    if not match:
        return None
    column = _xlsx_cell_column_index(ref)
    if column is None:
        return None
    return int(match.group(2)) - 1, column


def _xlsx_merge_ranges(root: ElementTree.Element, ns: str) -> list[tuple[int, int, int, int]]:
    ranges: list[tuple[int, int, int, int]] = []
    for item in root.findall(f"{ns}mergeCells/{ns}mergeCell"):
        ref = item.attrib.get("ref", "")
        if ":" not in ref:
            continue
        start_ref, end_ref = ref.split(":", 1)
        start = _xlsx_cell_ref_indices(start_ref)
        end = _xlsx_cell_ref_indices(end_ref)
        if start is None or end is None:
            continue
        start_row, start_col = start
        end_row, end_col = end
        if start_row > end_row:
            start_row, end_row = end_row, start_row
        if start_col > end_col:
            start_col, end_col = end_col, start_col
        ranges.append((start_row, start_col, end_row, end_col))
    return ranges[:500]


def _apply_xlsx_merges(indexed_rows: dict[int, list[str]], ranges: list[tuple[int, int, int, int]]) -> list[list[str]]:
    rows = {row_index: list(values) for row_index, values in indexed_rows.items()}
    for start_row, start_col, end_row, end_col in ranges:
        source_row = rows.get(start_row, [])
        source_value = source_row[start_col].strip() if start_col < len(source_row) else ""
        if not source_value:
            continue
        for row_index in range(start_row, end_row + 1):
            values = rows.setdefault(row_index, [])
            if len(values) <= end_col:
                values.extend([""] * (end_col + 1 - len(values)))
            for column_index in range(start_col, end_col + 1):
                if not values[column_index].strip():
                    values[column_index] = source_value
    return [
        rows[row_index]
        for row_index in sorted(rows)
        if any(cell.strip() for cell in rows[row_index])
    ][:80]


def _table_to_markdown(rows: list[list[str]]) -> list[str]:
    if not rows:
        return []
    width = max(len(row) for row in rows)
    normalized = [(row + [""] * width)[:width] for row in rows]
    header = [_clean_cell(value) or f"Column {index + 1}" for index, value in enumerate(normalized[0])]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in range(width)) + " |"]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(_clean_cell(value) for value in row) + " |")
    return lines


def _clean_cell(value: str) -> str:
    return " ".join(str(value).split()).replace("|", "\\|")


def _image_metadata(path: Path) -> dict[str, int]:
    try:
        data = path.read_bytes()[:64]
    except OSError:
        return {}
    suffix = path.suffix.lower()
    if suffix == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return {"width": width, "height": height}
    if suffix == ".gif" and data[:6] in {b"GIF87a", b"GIF89a"} and len(data) >= 10:
        width, height = struct.unpack("<HH", data[6:10])
        return {"width": width, "height": height}
    return {}


def _parse_json_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise TypeError("LLM response must be a JSON object")
    return parsed


def _summary(text: str, limit: int = 220) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:limit] if collapsed else "No text content extracted."


def _evidence_type_for_path(relative_path: str, suffix: str) -> str:
    lowered = relative_path.casefold()
    if "test" in lowered or lowered.startswith("tests/"):
        return EvidenceType.TEST.value
    if suffix in CONFIG_EXTENSIONS or _is_project_dotfile(Path(relative_path).name) or any(token in lowered for token in ("/config/", "\\config\\", ".env")):
        return EvidenceType.CONFIG.value
    if suffix in CODE_EXTENSIONS:
        return EvidenceType.RUNTIME_CODE.value
    if suffix in MARKDOWN_EXTENSIONS or suffix == ".txt" or suffix in DOC_EXTENSIONS:
        return EvidenceType.DOC.value
    return EvidenceType.GENERIC.value


def _is_project_dotfile(name: str) -> bool:
    lowered = str(name).casefold()
    return lowered in PROJECT_DOTFILE_NAMES or lowered.startswith(".env.")


def _dotfile_tags(name: str) -> list[str]:
    lowered = str(name).casefold()
    if lowered.startswith(".env"):
        return ["env", "dotenv", lowered.lstrip(".")]
    return [lowered.lstrip(".")]


def _normalized_markdown_path(relative_path: str) -> str:
    if _needs_short_artifact_path(relative_path):
        return _short_artifact_path(relative_path, ".md")
    return f"{relative_path}.md"


def _manifest_path(relative_path: str) -> str:
    if _needs_short_artifact_path(relative_path):
        return _short_artifact_path(relative_path, ".manifest.json")
    return f"{relative_path}.manifest.json"


def _attributes_path(relative_path: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", relative_path).strip("._") or stable_id(relative_path)
    if len(safe) > 120:
        safe_name = _safe_artifact_name(Path(relative_path).name)
        safe = f"{stable_id(relative_path)}_{safe_name}"[:140].rstrip("._")
    return f"attributes/{safe}.attributes.json"


def _needs_short_artifact_path(relative_path: str) -> bool:
    path = Path(relative_path)
    return len(relative_path) > 150 or any(len(part) > 120 for part in path.parts)


def _short_artifact_path(relative_path: str, suffix: str) -> str:
    safe_name = _safe_artifact_name(Path(relative_path).name)
    return f"_long_paths/{stable_id(relative_path)}/{safe_name}{suffix}"


def _safe_artifact_name(name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.\-\u4e00-\u9fff]+", "_", name).strip(" ._")
    if not stem:
        stem = "file"
    return stem[:80].rstrip(" ._") or "file"


def _unsupported_markdown(title: str, relative_path: str) -> str:
    return f"# {title}\n\nSource: `{relative_path}`\n\nUnsupported or binary file. Original content was not read into the mirror.\n"


def _render_overview(manifests: list[Manifest]) -> str:
    lines = ["# Knowledge Overview", "", f"Generated: {utc_now()}", "", "## Files", ""]
    for manifest in sorted(manifests, key=lambda item: item.source_path):
        tags = ", ".join(manifest.tags[:8])
        lines.append(
            f"- `{manifest.source_path}` -> `{manifest.normalized_path}` "
            f"type={manifest.file_type} status={manifest.status} tags={tags} - {manifest.summary}"
        )
    return "\n".join(lines) + "\n"


def _sha256(path: Path, *, limit: int = 64 * 1024 * 1024) -> str | None:
    if path.stat().st_size > limit:
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _should_ignore(relative_path: str) -> bool:
    parts = Path(relative_path).parts
    ignored = {".git", "__pycache__", "node_modules", ".pytest_cache", ".venv", ".mypy_cache", ".ruff_cache"}
    for index, part in enumerate(parts):
        if part in ignored:
            return True
        if part.startswith(".") and index < len(parts) - 1:
            return True
    return False


def _is_media(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS | {".pdf"}


def _string_list(value: object) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result
