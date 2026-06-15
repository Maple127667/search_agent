from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any
import hashlib
import json


NORMALIZATION_VERSION = 2


class FileStatus(StrEnum):
    ACTIVE = "active"
    PENDING = "pending"
    FAILED = "failed"
    UNSUPPORTED = "unsupported"


class EvidenceType(StrEnum):
    RUNTIME_CODE = "runtime_code"
    TEST = "test"
    CONFIG = "config"
    DOC = "doc"
    MEDIA = "media"
    DATA = "data"
    GENERIC = "generic"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(value: str, *, prefix: str = "") -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}{digest}" if prefix else digest


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    source_path: str
    normalized_path: str
    span: str
    text: str
    summary: str = ""
    tags: list[str] = field(default_factory=list)
    evidence_type: str = EvidenceType.GENERIC.value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_path=str(data["source_path"]),
            normalized_path=str(data["normalized_path"]),
            span=str(data.get("span", "")),
            text=str(data.get("text", "")),
            summary=str(data.get("summary", "")),
            tags=[str(item) for item in data.get("tags", [])],
            evidence_type=str(data.get("evidence_type", EvidenceType.GENERIC.value)),
        )


@dataclass(slots=True)
class Manifest:
    source_path: str
    normalized_path: str
    file_type: str
    status: str = FileStatus.ACTIVE.value
    summary: str = ""
    tags: list[str] = field(default_factory=list)
    attributes_path: str = ""
    chunk_ids: list[str] = field(default_factory=list)
    size: int = 0
    mtime_ns: int = 0
    content_hash: str | None = None
    normalization_version: int = NORMALIZATION_VERSION
    error: str | None = None
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Manifest":
        return cls(
            source_path=str(data["source_path"]),
            normalized_path=str(data["normalized_path"]),
            file_type=str(data.get("file_type", "")),
            status=str(data.get("status", FileStatus.ACTIVE.value)),
            summary=str(data.get("summary", "")),
            tags=[str(item) for item in data.get("tags", [])],
            attributes_path=str(data.get("attributes_path", "")),
            chunk_ids=[str(item) for item in data.get("chunk_ids", [])],
            size=int(data.get("size", 0)),
            mtime_ns=int(data.get("mtime_ns", 0)),
            content_hash=data.get("content_hash"),
            normalization_version=int(data.get("normalization_version", 0) or 0),
            error=data.get("error"),
            updated_at=str(data.get("updated_at", utc_now())),
        )


@dataclass(slots=True)
class Attributes:
    source_path: str
    normalized_path: str
    file_type: str
    status: str = FileStatus.ACTIVE.value
    summary: str = ""
    tags: list[str] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    config_keys: list[str] = field(default_factory=list)
    symbol_details: list[dict[str, Any]] = field(default_factory=list)
    ocr: str = ""
    objects: list[str] = field(default_factory=list)
    visible_text: list[str] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)
    inferences: list[str] = field(default_factory=list)
    model: str = ""
    normalization_version: int = NORMALIZATION_VERSION
    error: str | None = None
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chunks"] = [chunk.to_dict() for chunk in self.chunks]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Attributes":
        return cls(
            source_path=str(data["source_path"]),
            normalized_path=str(data["normalized_path"]),
            file_type=str(data.get("file_type", "")),
            status=str(data.get("status", FileStatus.ACTIVE.value)),
            summary=str(data.get("summary", "")),
            tags=[str(item) for item in data.get("tags", [])],
            chunks=[Chunk.from_dict(item) for item in data.get("chunks", [])],
            symbols=[str(item) for item in data.get("symbols", [])],
            imports=[str(item) for item in data.get("imports", [])],
            config_keys=[str(item) for item in data.get("config_keys", [])],
            symbol_details=[
                {
                    "name": str(item.get("name", "")),
                    "kind": str(item.get("kind", "symbol")),
                    "line": int(item.get("line", 0) or 0),
                }
                for item in data.get("symbol_details", [])
                if isinstance(item, dict) and item.get("name")
            ],
            ocr=str(data.get("ocr", "")),
            objects=[str(item) for item in data.get("objects", [])],
            visible_text=[str(item) for item in data.get("visible_text", [])],
            segments=list(data.get("segments", [])),
            inferences=[str(item) for item in data.get("inferences", [])],
            model=str(data.get("model", "")),
            normalization_version=int(data.get("normalization_version", 0) or 0),
            error=data.get("error"),
            updated_at=str(data.get("updated_at", utc_now())),
        )


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
