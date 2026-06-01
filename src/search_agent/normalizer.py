from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import shutil
import sqlite3
import struct
import subprocess
import tempfile
import zipfile
from xml.etree import ElementTree

from .llm import ChatClient, image_content_part
from .models import Attributes, Chunk, EvidenceType, FileStatus, Manifest, stable_id, utc_now, write_json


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
    ".jsx",
    ".log",
    ".lua",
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
CODE_EXTENSIONS = {".c", ".cc", ".cpp", ".h", ".hpp", ".js", ".jsx", ".lua", ".py", ".rs", ".sh", ".ts", ".tsx"}
CONFIG_EXTENSIONS = {".cfg", ".conf", ".ini", ".json", ".toml", ".yaml", ".yml", ".xml"}
DOC_EXTENSIONS = {".docx", ".pdf"}
SHEET_EXTENSIONS = {".xlsx", ".xlsm"}
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}


@dataclass(frozen=True, slots=True)
class SyncOptions:
    llm_normalize: bool = False
    env_file: str | Path | None = ".env"
    video_sample_interval_seconds: int = 5
    video_max_frames: int = 60
    video_max_duration_seconds: int = 600
    llm_limit: int | None = None
    refresh_failed: bool = True


@dataclass(frozen=True, slots=True)
class SyncResult:
    normalized_root: str
    source_root: str
    manifest_count: int
    llm_attempted: int
    index_path: str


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

    manifests: list[Manifest] = []
    llm_attempted = 0
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        relative_path = path.relative_to(source).as_posix()
        if _should_ignore(relative_path):
            continue
        use_llm = options.llm_normalize and _is_media(path)
        if use_llm and options.llm_limit is not None and llm_attempted >= options.llm_limit:
            use_llm = False
        if use_llm:
            llm_attempted += 1
        manifest = normalize_file(
            source,
            normalized,
            path,
            llm_normalize=use_llm,
            vision_client=vision_client,
            options=options,
        )
        manifests.append(manifest)

    overview = _render_overview(manifests)
    (normalized / "_overview.md").write_text(overview, encoding="utf-8")
    from .indexer import build_index

    index_path = build_index(normalized)
    return SyncResult(
        normalized_root=str(normalized),
        source_root=str(source),
        manifest_count=len(manifests),
        llm_attempted=llm_attempted,
        index_path=str(index_path),
    )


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
    try:
        if source_file.suffix.lower() in IMAGE_EXTENSIONS:
            markdown, attributes = _normalize_image(source_file, attributes, llm_normalize, vision_client)
        elif source_file.suffix.lower() in VIDEO_EXTENSIONS:
            markdown, attributes = _normalize_video(source_file, attributes, llm_normalize, vision_client, options)
        elif source_file.suffix.lower() in SHEET_EXTENSIONS:
            markdown, attributes = _normalize_xlsx(source_file, attributes)
        elif source_file.suffix.lower() == ".docx":
            markdown, attributes = _normalize_docx(source_file, attributes)
        elif source_file.suffix.lower() == ".pdf":
            markdown, attributes = _normalize_pdf(source_file, attributes)
        elif source_file.suffix.lower() in TEXT_EXTENSIONS:
            markdown, attributes = _normalize_text(source_file, attributes)
        else:
            markdown = _unsupported_markdown(source_file.name, relative_path)
            attributes.status = FileStatus.UNSUPPORTED.value
            attributes.summary = "Unsupported or binary file; content was not read into the mirror."
            attributes.tags = _dedupe([source_file.suffix.lower().lstrip(".") or "binary", "unsupported"])
    except Exception as exc:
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
    text = source_file.read_text(encoding="utf-8", errors="replace")
    evidence_type = _evidence_type_for_path(attributes.source_path, source_file.suffix.lower())
    symbols = _extract_symbols(text, source_file.suffix.lower())
    imports = _extract_imports(text, source_file.suffix.lower())
    config_keys = _extract_config_keys(text, source_file.suffix.lower())
    tags = _dedupe([source_file.suffix.lower().lstrip("."), *symbols[:12], *config_keys[:8]])
    chunks = _chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=evidence_type, tags=tags)
    attributes.summary = _summary(text)
    attributes.tags = tags
    attributes.symbols = symbols
    attributes.imports = imports
    attributes.config_keys = config_keys
    attributes.chunks = chunks
    body = [
        f"# {source_file.name}",
        "",
        f"Source: `{attributes.source_path}`",
        "",
        "## Summary",
        "",
        attributes.summary,
        "",
    ]
    if symbols:
        body.extend(["## Symbols", "", ", ".join(f"`{item}`" for item in symbols[:40]), ""])
    if imports:
        body.extend(["## Imports", "", ", ".join(f"`{item}`" for item in imports[:40]), ""])
    body.extend(["## Content", "", text[:200_000]])
    return "\n".join(body), attributes


def _normalize_image(
    source_file: Path,
    attributes: Attributes,
    llm_normalize: bool,
    vision_client: ChatClient | None,
) -> tuple[str, Attributes]:
    metadata = _image_metadata(source_file)
    attributes.tags = _dedupe(["image", source_file.suffix.lower().lstrip("."), *[f"{k}:{v}" for k, v in metadata.items()]])
    attributes.summary = "Image media; visual LLM normalization pending."
    if llm_normalize and vision_client is not None:
        try:
            enrichment = _ask_media_llm(vision_client, source_file, attributes, media_kind="image")
            _apply_media_enrichment(attributes, enrichment, model=getattr(vision_client, "model", "vision"))
        except Exception as exc:
            attributes.status = FileStatus.FAILED.value
            attributes.error = str(exc)
            attributes.summary = "Image media; visual LLM normalization failed."
            attributes.tags = _dedupe([*attributes.tags, "llm_failed"])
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
            attributes.status = FileStatus.FAILED.value
            attributes.error = str(exc)
            attributes.summary = "Video media; visual LLM normalization failed."
            attributes.tags = _dedupe([*attributes.tags, "llm_failed"])
        finally:
            if frame_paths:
                shutil.rmtree(Path(frame_paths[0]).parent, ignore_errors=True)
    markdown = _media_markdown(source_file.name, attributes, metadata={"sample_interval_seconds": options.video_sample_interval_seconds})
    return markdown, attributes


def _normalize_docx(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    text_parts: list[str] = []
    tables: list[list[list[str]]] = []
    with zipfile.ZipFile(source_file) as archive:
        root = ElementTree.fromstring(archive.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    for paragraph in root.iter(f"{ns}p"):
        text = "".join(node.text or "" for node in paragraph.iter(f"{ns}t")).strip()
        if text:
            text_parts.append(text)
    text = "\n".join(text_parts)
    attributes.summary = _summary(text or f"DOCX document with {len(tables)} tables.")
    attributes.tags = _dedupe(["docx", "document"])
    attributes.chunks = _chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=EvidenceType.DOC.value, tags=attributes.tags)
    return f"# {source_file.name}\n\n## Text\n\n{text}\n", attributes


def _normalize_xlsx(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    rows_text: list[str] = []
    sheets = _read_xlsx_preview(source_file)
    for sheet_name, rows in sheets:
        rows_text.append(f"## {sheet_name}")
        rows_text.extend(_table_to_markdown(rows[:30]))
        rows_text.append("")
    text = "\n".join(rows_text)
    attributes.summary = _summary(text or "Spreadsheet workbook.")
    attributes.tags = _dedupe(["xlsx", "spreadsheet", *[name for name, _rows in sheets[:6]]])
    attributes.chunks = _chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=EvidenceType.DATA.value, tags=attributes.tags)
    return f"# {source_file.name}\n\n{text}\n", attributes


def _normalize_pdf(source_file: Path, attributes: Attributes) -> tuple[str, Attributes]:
    text = ""
    error = None
    try:
        import pypdf

        reader = pypdf.PdfReader(str(source_file))
        text = "\n\n".join((page.extract_text() or "") for page in reader.pages[:40]).strip()
    except Exception as exc:
        error = str(exc)
    if not text:
        attributes.status = FileStatus.FAILED.value
        attributes.error = error or "no PDF text extracted"
        attributes.summary = "PDF text extraction failed."
        attributes.tags = ["pdf", "text_extraction_failed"]
    else:
        attributes.summary = _summary(text)
        attributes.tags = ["pdf", "document"]
        attributes.chunks = _chunk_text(attributes.source_path, attributes.normalized_path, text, evidence_type=EvidenceType.DOC.value, tags=attributes.tags)
    return f"# {source_file.name}\n\n## Text\n\n{text or attributes.error}\n", attributes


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
    data.setdefault("frames", [{"time": f"{index * options.video_sample_interval_seconds}s", "path": Path(frame).name} for index, frame in enumerate(frames)])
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
    return Attributes(
        source_path=relative_path,
        normalized_path=normalized_path,
        file_type=source_file.suffix.lower().lstrip(".") or "file",
        tags=[source_file.suffix.lower().lstrip(".") or "file"],
    )


def _chunk_text(
    source_path: str,
    normalized_path: str,
    text: str,
    *,
    evidence_type: str,
    tags: list[str],
    max_chars: int = 2400,
) -> list[Chunk]:
    lines = text.splitlines()
    chunks: list[Chunk] = []
    buffer: list[str] = []
    start_line = 1
    for index, line in enumerate(lines, start=1):
        if not buffer:
            start_line = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(_chunk(source_path, normalized_path, start_line, index, chunk_text, evidence_type, tags))
            buffer = []
    if buffer:
        chunk_text = "\n".join(buffer).strip()
        if chunk_text:
            chunks.append(_chunk(source_path, normalized_path, start_line, len(lines), chunk_text, evidence_type, tags))
    if not chunks and text.strip():
        chunks.append(_chunk(source_path, normalized_path, 1, 1, text.strip(), evidence_type, tags))
    return chunks


def _chunk(
    source_path: str,
    normalized_path: str,
    start_line: int,
    end_line: int,
    text: str,
    evidence_type: str,
    tags: list[str],
) -> Chunk:
    chunk_id = stable_id(f"{source_path}:{start_line}:{end_line}:{text[:80]}", prefix="chk_")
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


def _extract_symbols(text: str, suffix: str) -> list[str]:
    patterns = [
        r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\bfunction\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\b(?:class|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:function|\([^)]*\)\s*=>)",
    ]
    symbols: list[str] = []
    for pattern in patterns:
        symbols.extend(re.findall(pattern, text))
    if suffix in {".h", ".hpp", ".c", ".cc", ".cpp"}:
        symbols.extend(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*(?:const\s*)?[{;]", text))
    return _dedupe(symbols)[:80]


def _extract_imports(text: str, suffix: str) -> list[str]:
    imports = re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_./-]+)", text, flags=re.MULTILINE)
    imports.extend(re.findall(r'^\s*#include\s+[<"]([^>"]+)[>"]', text, flags=re.MULTILINE))
    imports.extend(re.findall(r'^\s*(?:const|let|var)?\s*\w*\s*=\s*require\(["\']([^"\']+)["\']\)', text, flags=re.MULTILINE))
    return _dedupe(imports)[:80]


def _extract_config_keys(text: str, suffix: str) -> list[str]:
    keys: list[str] = []
    if suffix in CONFIG_EXTENSIONS:
        keys.extend(re.findall(r"^\s*([A-Za-z0-9_.-]+)\s*[:=]", text, flags=re.MULTILINE))
        keys.extend(re.findall(r'"([A-Za-z0-9_.-]+)"\s*:', text))
    return _dedupe(keys)[:100]


def _read_xlsx_preview(path: Path) -> list[tuple[str, list[list[str]]]]:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    with zipfile.ZipFile(path) as archive:
        shared = []
        try:
            root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = ["".join(node.text or "" for node in item.iter(f"{ns}t")) for item in root.findall(f"{ns}si")]
        except KeyError:
            pass
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        rel_targets = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels.findall(f"{rel_ns}Relationship")}
        result = []
        for sheet in workbook.findall(f"{ns}sheets/{ns}sheet")[:20]:
            rel_id = sheet.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", "")
            target = rel_targets.get(rel_id, "")
            sheet_path = "xl/" + target.lstrip("/") if not target.startswith("xl/") else target
            rows = []
            sheet_root = ElementTree.fromstring(archive.read(sheet_path))
            for row in sheet_root.findall(f"{ns}sheetData/{ns}row")[:80]:
                values = []
                for cell in row.findall(f"{ns}c"):
                    value = cell.find(f"{ns}v")
                    if value is None or value.text is None:
                        values.append("")
                    elif cell.attrib.get("t") == "s":
                        index = int(value.text)
                        values.append(shared[index] if 0 <= index < len(shared) else "")
                    else:
                        values.append(value.text)
                if any(item.strip() for item in values):
                    rows.append(values)
            result.append((sheet.attrib.get("name", "Sheet"), rows))
        return result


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
    if suffix in CONFIG_EXTENSIONS or any(token in lowered for token in ("/config/", "\\config\\", ".env")):
        return EvidenceType.CONFIG.value
    if suffix in CODE_EXTENSIONS:
        return EvidenceType.RUNTIME_CODE.value
    if suffix in {".md", ".txt"} or suffix in DOC_EXTENSIONS:
        return EvidenceType.DOC.value
    return EvidenceType.GENERIC.value


def _normalized_markdown_path(relative_path: str) -> str:
    return f"{relative_path}.md"


def _manifest_path(relative_path: str) -> str:
    return f"{relative_path}.manifest.json"


def _attributes_path(relative_path: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", relative_path).strip("._") or stable_id(relative_path)
    return f"attributes/{safe}.attributes.json"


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
    ignored = {".git", "__pycache__", "node_modules", ".pytest_cache", ".venv"}
    return any(part in ignored or part.startswith(".") for part in parts)


def _is_media(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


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
