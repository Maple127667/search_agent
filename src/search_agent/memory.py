from __future__ import annotations

from pathlib import Path
from typing import Any
import json
import re

from .models import Attributes, Chunk, FileStatus, Manifest, stable_id, utc_now, write_json
from .secrets import looks_like_secret


AGENT_ROOT = "_agent_workspace"
MEMORY_DIR = f"{AGENT_ROOT}/memory"
FILES_DIR = f"{AGENT_ROOT}/files"
KNOWLEDGE_DIR = f"{AGENT_ROOT}/knowledge"


def _agent_workspace_root() -> str:
    return AGENT_ROOT


def save_memory(
    normalized_root: str | Path,
    *,
    title: str,
    content: str,
    tags: list[str] | None = None,
    kind: str = "note",
    category: str = "notes",
) -> dict:
    root = Path(normalized_root).resolve()
    agent_root = _agent_workspace_root()
    title = title.strip() or "未命名记忆"
    content = content.strip()
    if not content:
        raise ValueError("memory content cannot be empty")
    if looks_like_secret(f"{title}\n{content}"):
        raise ValueError("content looks like a secret; save it in the secrets store instead of indexed memory")
    clean_category = _safe_category(category)
    memory_id = stable_id(f"{utc_now()}:{title}:{content[:120]}", prefix="mem_")
    memory_dir = f"{agent_root}/memory"
    relative_md = f"{memory_dir}/{clean_category}/{memory_id}.md"
    all_tags = _dedupe(["memory", kind, clean_category, *(tags or [])])
    markdown = _memory_markdown(title=title, content=content, tags=all_tags, kind=kind)
    _write_indexed_artifact(
        root,
        relative_md=relative_md,
        title=title,
        content=markdown,
        summary=_summary(content),
        tags=all_tags,
        file_type="memory",
        source_kind="agent_memory",
    )
    log_path = root / memory_dir / "memories.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    item = {
        "memory_id": memory_id,
        "title": title,
        "kind": kind,
        "category": clean_category,
        "tags": all_tags,
        "path": relative_md,
        "summary": _summary(content),
        "created_at": utc_now(),
    }
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return item


def save_agent_file(
    normalized_root: str | Path,
    *,
    relative_path: str,
    content: str,
    tags: list[str] | None = None,
) -> dict:
    root = Path(normalized_root).resolve()
    agent_root = _agent_workspace_root()
    clean = _safe_agent_file_path(relative_path)
    target_relative = f"{agent_root}/files/{clean}"
    suffix = Path(clean).suffix.lower()
    if suffix not in {".md", ".json", ".txt"}:
        raise ValueError("agent files must use .md, .json, or .txt")
    if looks_like_secret(content):
        raise ValueError("content looks like a secret; save it in the secrets store instead of an indexed agent file")
    if suffix == ".json":
        json.loads(content or "{}")
    all_tags = _dedupe(["agent_file", *(tags or [])])
    _write_indexed_artifact(
        root,
        relative_md=target_relative,
        title=Path(clean).name,
        content=content,
        summary=_summary(content),
        tags=all_tags,
        file_type=suffix.lstrip(".") or "agent_file",
        source_kind="agent_file",
    )
    return {
        "path": target_relative,
        "tags": all_tags,
        "summary": _summary(content),
        "updated_at": utc_now(),
    }


def save_query_expansion(
    normalized_root: str | Path,
    *,
    triggers: list[str],
    terms: list[str],
    note: str = "",
) -> dict:
    root = Path(normalized_root).resolve()
    agent_root = _agent_workspace_root()
    clean_triggers = _dedupe(triggers)
    clean_terms = _dedupe(terms)
    if not clean_triggers or not clean_terms:
        raise ValueError("query expansion requires triggers and terms")
    combined = "\n".join([*clean_triggers, *clean_terms, note])
    if looks_like_secret(combined):
        raise ValueError("query expansion looks like a secret; save it in the secrets store instead")

    relative_path = f"{agent_root}/knowledge/query_expansions.json"
    path = root / relative_path
    data = _read_query_expansion_file(path)
    rules = data.setdefault("query_expansions", [])
    existing = {
        (
            tuple(str(item).casefold() for item in _string_list(rule.get("triggers"))),
            tuple(str(item).casefold() for item in _string_list(rule.get("terms"))),
        )
        for rule in rules
        if isinstance(rule, dict)
    }
    key = (tuple(item.casefold() for item in clean_triggers), tuple(item.casefold() for item in clean_terms))
    if key not in existing:
        rules.append(
            {
                "triggers": clean_triggers,
                "terms": clean_terms,
                "note": note.strip(),
                "created_at": utc_now(),
            }
        )
    content = json.dumps(data, ensure_ascii=False, indent=2)
    _write_indexed_artifact(
        root,
        relative_md=relative_path,
        title="Query expansion knowledge",
        content=content,
        summary=f"{', '.join(clean_triggers)} -> {', '.join(clean_terms)}",
        tags=["knowledge", "query_expansion", "retrieval"],
        file_type="json",
        source_kind="agent_knowledge",
    )
    return {
        "path": relative_path,
        "triggers": clean_triggers,
        "terms": clean_terms,
        "rule_count": len(rules),
        "updated_at": utc_now(),
    }


def list_memories(normalized_root: str | Path, *, limit: int = 100) -> dict:
    root = Path(normalized_root).resolve()
    log_path = root / _agent_workspace_root() / "memory" / "memories.jsonl"
    items: list[dict[str, Any]] = []
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    items = list(reversed(items))[:limit]
    return {"items": items, "count": len(items), "memory_log": str(log_path)}


def _read_query_expansion_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"query_expansions": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"query_expansions": []}
    if not isinstance(data, dict):
        return {"query_expansions": []}
    entries = data.get("query_expansions")
    if not isinstance(entries, list):
        data["query_expansions"] = []
    return data


def _write_indexed_artifact(
    root: Path,
    *,
    relative_md: str,
    title: str,
    content: str,
    summary: str,
    tags: list[str],
    file_type: str,
    source_kind: str,
) -> None:
    md_path = root / relative_md
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(content.rstrip() + "\n", encoding="utf-8")
    chunks = _chunks(relative_md, content, tags=tags)
    attributes_path = _attributes_path(relative_md)
    attributes = Attributes(
        source_path=relative_md,
        normalized_path=relative_md,
        file_type=file_type,
        status=FileStatus.ACTIVE.value,
        summary=summary,
        tags=tags,
        chunks=chunks,
    )
    manifest = Manifest(
        source_path=relative_md,
        normalized_path=relative_md,
        file_type=file_type,
        status=FileStatus.ACTIVE.value,
        summary=summary,
        tags=tags,
        attributes_path=attributes_path,
        chunk_ids=[chunk.chunk_id for chunk in chunks],
    )
    write_json(root / attributes_path, attributes.to_dict())
    write_json(root / f"{relative_md}.manifest.json", {**manifest.to_dict(), "source_kind": source_kind})


def _memory_markdown(*, title: str, content: str, tags: list[str], kind: str) -> str:
    return "\n".join(
        [
            f"# {title}",
            "",
            f"- kind: `{kind}`",
            f"- created_at: `{utc_now()}`",
            f"- tags: {', '.join(f'`{tag}`' for tag in tags)}",
            "",
            "## 内容",
            "",
            content,
        ]
    )


def _chunks(relative_path: str, text: str, *, tags: list[str], max_chars: int = 2200) -> list[Chunk]:
    parts: list[Chunk] = []
    lines = text.splitlines()
    buffer: list[str] = []
    start = 1
    for index, line in enumerate(lines, start=1):
        if not buffer:
            start = index
        buffer.append(line)
        if sum(len(item) + 1 for item in buffer) >= max_chars:
            parts.append(_chunk(relative_path, start, index, "\n".join(buffer), tags))
            buffer = []
    if buffer:
        parts.append(_chunk(relative_path, start, len(lines), "\n".join(buffer), tags))
    return parts


def _chunk(relative_path: str, start: int, end: int, text: str, tags: list[str]) -> Chunk:
    return Chunk(
        chunk_id=stable_id(f"{relative_path}:{start}:{end}:{text[:100]}", prefix="chk_"),
        source_path=relative_path,
        normalized_path=relative_path,
        span=f"L{start}-L{end}",
        text=text,
        summary=_summary(text),
        tags=tags,
        evidence_type="memory",
    )


def _attributes_path(relative_md: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "__", relative_md).strip("._")
    return f"attributes/{safe}.attributes.json"


def _safe_agent_file_path(relative_path: str) -> str:
    clean = str(relative_path or "").strip().replace("\\", "/").lstrip("/")
    if not clean or ".." in Path(clean).parts:
        raise ValueError("invalid agent file path")
    return clean


def _safe_category(value: str) -> str:
    text = str(value or "").strip().replace("\\", "/").split("/")[-1]
    text = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fff]+", "_", text).strip("._-")
    return text[:48] or "notes"


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _summary(text: str, limit: int = 180) -> str:
    collapsed = " ".join(str(text).split())
    return collapsed[:limit] if collapsed else "Empty content."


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
